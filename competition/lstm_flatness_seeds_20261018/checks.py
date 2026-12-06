"""CPU-only equivalence and causal checks; no new DEV target is scored."""
import copy,dataclasses,hashlib,importlib.util,json
import numpy as np
import torch
from torch import nn
import seeds as s
a=s.a


def equal(left,right):
    assert left.keys()==right.keys()
    for key in left:torch.testing.assert_close(left[key],right[key],rtol=0,atol=0)


def main():
    protocol=s.validate();a.runtime();data=a.Data();changed=a.Data();origin=720;changed.values[origin:]*=19
    bank=a.Bank(data,origin,s.config('candidate',42),'cpu');other=a.Bank(changed,origin,s.config('candidate',42),'cpu')
    batch=bank.batch(torch.tensor([0]));other_batch=other.batch(torch.tensor([0]));equal(batch,other_batch)
    hashes={};reports=[];old_initial_hashes={}
    for seed in s.SEEDS:
        for role in s.METHODS:
            cfg=s.config(role,seed);original=next(c for c in s.old.configurations() if c.name==cfg.name);original.seed=seed
            assert dataclasses.asdict(cfg)==dataclasses.asdict(original)
            a.runtime(seed);model=a.Model(cfg);h=s.state_hash(model);hashes[f'{role}/{seed}']=h
            if seed==42:
                for o in s.DEV:
                    _,_,meta=s.original_paths(role,o)
                    old_initial_hashes[f'{role}/{o}']=a.read_json(meta)['identity']['initial_state_sha256']
            for o in s.DEV:
                count=len(range(max(288,cfg.lookback),o,6))
                indices=s.old.sampler(seed,o,count,cfg.windows)
                generator=torch.Generator().manual_seed(seed*100000+o)
                expected=torch.randint(count,(600,4),generator=generator)
                torch.testing.assert_close(indices,expected,rtol=0,atol=0)
            if seed==42:continue
            reference=copy.deepcopy(model);opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.01)
            opt_ref=torch.optim.AdamW(reference.parameters(),lr=cfg.lr,weight_decay=.01)
            for step in [1,2]:
                info=s.one_update(model,opt,lambda:a.loss(model(batch),batch,cfg,bank.scales),cfg,origin,step,'cpu')
                rng=torch.get_rng_state().clone()
                expected=s.old.optimize(reference,opt_ref,lambda:a.loss(reference(batch),batch,cfg,bank.scales),
                                        s.old.rng_seed(seed,origin,step),'cpu',.05 if role=='candidate' else None)
                equal(model.state_dict(),reference.state_dict());assert info==expected and torch.equal(rng,torch.get_rng_state())
                assert info['unperturbed_parameters_restored_exactly']
            pred=a.infer(model,bank);np.testing.assert_array_equal(pred,a.infer(model,other))
            path=s.ROOT/f'runs/cpu_check_{role}_{seed}.pt';path.parent.mkdir(parents=True,exist_ok=True);torch.save(model.state_dict(),path)
            reloaded=a.Model(cfg);reloaded.load_state_dict(torch.load(path,weights_only=True));np.testing.assert_array_equal(pred,a.infer(reloaded,bank))
            reports.append({'role':role,'seed':seed,'short_step_bitwise_old_runner_equivalence':True,'same_next_rng':True,
                            'same_rho_loss_dropout':True,'prefix_prediction_invariance':True,'reload_exact':True})
    for seed in s.SEEDS:assert hashes[f'candidate/{seed}']==hashes[f'control/{seed}']
    for o in s.DEV:assert old_initial_hashes[f'candidate/{o}']==old_initial_hashes[f'control/{o}']
    for cutoff in [288,714,720]:
        seasonal=a.seasonal(data.values,cutoff);np.testing.assert_array_equal(seasonal,a.seasonal(data.values[:cutoff],cutoff))
        np.testing.assert_array_equal(seasonal[0],seasonal[288])
    class Toy(nn.Module):
        def __init__(self):super().__init__();self.weight=nn.Parameter(torch.zeros(2));self.register_buffer('count',torch.tensor(0))
    toy=Toy();avg=s.old.Averages();samples=[]
    for step in range(1,601):
        with torch.no_grad():toy.weight.copy_(torch.tensor([step/10.,-step/20.]));toy.count.fill_(step)
        avg.update(toy,step)
        if step>=50 and step%10==0:samples.append(toy.weight.detach().clone())
    assert avg.swa_count==56 and avg.ema_count==551 and int(avg.swa['count'])==600
    torch.testing.assert_close(avg.swa['weight'],torch.stack(samples).mean(0),rtol=1e-6,atol=1e-6)
    synthetic=[np.full((289,217),x,dtype=np.float32) for x in [1,4,10]]
    np.testing.assert_array_equal(s.mean_predictions(synthetic),np.full((289,217),5.,dtype=np.float64))
    spec=importlib.util.spec_from_file_location('seed_evaluate_check',s.ROOT/'evaluate.py')
    e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
    assert not e.eligible(e.describe(np.ones((3,5))))
    assert not e.eligible(e.describe(np.full((3,5),1-5e-9)))
    assert e.eligible(e.describe(np.full((3,5),.99)))
    result={'sources':s.stamp(),'checks':reports,'matched_initial_state_sha256':hashes,'swa_samples':56,'swa_final_integer':600,
            'old_initial_state_sha256':old_initial_hashes,'old_cpu_cross_build_initial_hash_equal':hashes['candidate/42']==old_initial_hashes['candidate/720'],
            'cross_build_initial_bitwise_equality_not_required':True,
            'sampler_shape':[600,4],'seed42_reused_files':len(protocol['reused_seed42_sha256']),
            'step289_prefix_checked':True,'equal_prediction_mean_float64':True,'selection_epsilon_checked':True,
            'cpu_only':True,'new_development_scores_read':False,'gpu_started':False,'environment':{'torch':str(torch.__version__),'numpy':np.__version__}}
    a.write_json(s.ROOT/'runs/cpu_checks.json',result)
    print(json.dumps({'passed':True,'short_equivalence_checks':len(reports),'reuse_files':result['seed42_reused_files'],'gpu_started':False}),flush=True)


if __name__=='__main__':main()
