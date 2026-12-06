"""CPU-only correctness, using prefix training labels; never score a DEV target."""
import copy,dataclasses,hashlib,json
import numpy as np
import torch
from torch import nn
import flatness as f

a=f.a


def state_equal(left,right):
    assert left.keys()==right.keys()
    for k in left:torch.testing.assert_close(left[k],right[k],rtol=0,atol=0)


def averaging_check():
    class Toy(nn.Module):
        def __init__(self):
            super().__init__();self.weight=nn.Parameter(torch.tensor([1.,2.]));self.register_buffer('count',torch.tensor(0))
    model=Toy();avg=f.Averages();expected=None;snapshots=[]
    for step in range(1,101):
        with torch.no_grad():model.weight.copy_(torch.tensor([step/10.,-step/20.]));model.count.fill_(step)
        current=model.weight.detach().clone();avg.update(model,step)
        if step==50:expected=current.clone()
        elif step>50:expected=.98*expected+.02*current
        if step>=50 and step%10==0:snapshots.append(current)
    torch.testing.assert_close(avg.ema['weight'],expected,rtol=1e-6,atol=1e-6)
    torch.testing.assert_close(avg.swa['weight'],torch.stack(snapshots).mean(0),rtol=1e-6,atol=1e-6)
    assert avg.ema_count==51 and avg.swa_count==6
    assert int(avg.ema['count'])==int(avg.swa['count'])==100
    return {'ema_count_at100':51,'swa_count_at100':6,'manual_formula':True,'nonfloat_latest_sample':True}


def optimizer_math_check():
    class Toy(nn.Module):
        def __init__(self):super().__init__();self.weight=nn.Parameter(torch.tensor([1.,-2.]))
    model=Toy();opt=torch.optim.AdamW(model.parameters(),lr=.02,weight_decay=0.)
    closure=lambda:model.weight.square().mean()
    first=float(closure().detach())
    for step in range(50):f.optimize(model,opt,closure,step,'cpu',.05)
    last=float(closure().detach());assert last<first*.5
    original=copy.deepcopy(model.state_dict());calls=[0]
    def fail_second():
        calls[0]+=1
        if calls[0]==2:raise RuntimeError('Intentional CPU restore test')
        return closure()
    try:f.optimize(model,opt,fail_second,123,'cpu',.05)
    except RuntimeError as error:assert str(error)=='Intentional CPU restore test'
    else:raise AssertionError('Expected deliberate second-pass exception')
    state_equal(original,model.state_dict())
    return {'quadratic_first_loss':first,'quadratic_last_loss':last,'second_pass_exception_restores_exactly':True}


def main():
    f.validate();a.runtime();data=a.Data();changed=a.Data();origin=720;changed.values[origin:]*=19
    reports=[];initial_hashes={}
    for head in ['normal','mq']:
        cfg=f.Config(name='cpu_check',head=head,prior=.5,peers=True,width=32,dropout=.1)
        bank=a.Bank(data,origin,cfg,'cpu');other=a.Bank(changed,origin,cfg,'cpu')
        for key,value in bank.batch(torch.tensor([0,len(bank.origins)-2])).items():
            torch.testing.assert_close(value,other.batch(torch.tensor([0,len(bank.origins)-2]))[key],rtol=0,atol=0)
        a.runtime();first=a.Model(cfg);second=copy.deepcopy(first)
        opt1=torch.optim.AdamW(first.parameters(),lr=1e-4,weight_decay=.01);opt2=torch.optim.AdamW(second.parameters(),lr=1e-4,weight_decay=.01)
        batch=bank.batch(torch.tensor([0]));rng_equal=True
        for step in range(1,4):
            info1=f.optimize(first,opt1,lambda:a.loss(first(batch),batch,cfg,bank.scales),123+step,'cpu',None)
            rng1=torch.get_rng_state().clone()
            info2=f.optimize(second,opt2,lambda:a.loss(second(batch),batch,cfg,bank.scales),123+step,'cpu',0.)
            state_equal(first.state_dict(),second.state_dict());rng_equal &= torch.equal(rng1,torch.get_rng_state())
            assert info1['first_loss']==info2['first_loss']==info2['update_loss']
        assert rng_equal
        for rho in [.02,.05]:
            info=f.optimize(first,opt1,lambda:a.loss(first(batch),batch,cfg,bank.scales),321,'cpu',rho)
            assert abs(info['perturbation_norm']-rho)<1e-6 and info['unperturbed_parameters_restored_exactly']
        first.eval();lastbatch=bank.batch(torch.tensor([len(bank.origins)-2]));masked=copy.deepcopy(lastbatch)
        missing=~masked['mask'].expand_as(masked['y']);masked['y'][missing]*=7;masked['target'][missing]+=.2
        with torch.no_grad():
            out=first(lastbatch);value=a.loss(out,lastbatch,cfg,bank.scales);value2=a.loss(out,masked,cfg,bank.scales)
        torch.testing.assert_close(value,value2,rtol=0,atol=0)
        pred=a.infer(first,bank);np.testing.assert_array_equal(pred,a.infer(first,other))
        for cutoff in [288,origin-6,origin]:
            s=a.seasonal(data.values,cutoff);np.testing.assert_array_equal(s,a.seasonal(data.values[:cutoff],cutoff));np.testing.assert_array_equal(s[0],s[288])
        path=f.ROOT/f'runs/cpu_check_{head}.pt';path.parent.mkdir(parents=True,exist_ok=True);torch.save(first.state_dict(),path)
        restored=a.Model(cfg);restored.load_state_dict(torch.load(path,weights_only=True));np.testing.assert_array_equal(pred,a.infer(restored,bank))
        assert not any(isinstance(module,nn.modules.batchnorm._BatchNorm) for module in first.modules())
        reports.append({'head':head,'zero_rho_equals_adamw_bitwise_three_steps':True,'same_dropout_and_next_rng':True,
            'perturbation_norm_checked':True,'parameter_restore_exact':True,'masked_future_labels_ignored':True,
            'prefix_features_prediction_invariant':True,'step289_past_only':True,'reload_exact':True,'no_batchnorm':True})
    for cfg in f.configurations():
        a.runtime();model=a.Model(cfg)
        h=hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
        initial_hashes[cfg.name]=h
    assert all(len({h for name,h in initial_hashes.items() if name.startswith(head+'_')})==1 for head in ['normal','mq'])
    result={'sources':f.stamp(),'device':'cpu','no_development_target_scoring':True,'head_checks':reports,
        'averaging':averaging_check(),'optimizer_math':optimizer_math_check(),'matched_initial_state_sha256':initial_hashes,
        'no_gpu_started':True,'environment':{'torch':str(torch.__version__),'numpy':np.__version__}}
    a.write_json(f.ROOT/'runs/cpu_checks.json',result);print(json.dumps({'passed_heads':len(reports),'averaging':result['averaging'],'dev_scored':False}),flush=True)


if __name__=='__main__':main()
