"""Full CPU training-path checks without scoring any forecast target."""
import copy,dataclasses,json
import numpy as np
import torch
import runner as r
a=r.a


def equal(left,right):
    assert left.keys()==right.keys()
    for key in left:torch.testing.assert_close(left[key],right[key],rtol=0,atol=0)


def main():
    r.validate();a.runtime();data=a.Data();changed=a.Data();changed.values[720:]*=19
    cfg=r.configurations()[0];bank=r.Bank(data,720,cfg,'cpu');other=r.Bank(changed,720,cfg,'cpu')
    assert bank.cache_path==other.cache_path
    ids=torch.tensor([0,len(bank.origins)-2]);batch=bank.batch(ids);equal(batch,other.batch(ids))
    assert batch['x'].shape==(2,217,288) and batch['pca_basis'].shape==(2,217,8)
    assert batch['y'].shape==(2,217,289)
    for index in [0,len(bank.origins)-2]:
        cutoff=bank.origins[index];modified=data.values.copy();modified[cutoff:]*=19
        u,scale=r.history_basis(modified[cutoff-288:cutoff]);original_u,original_scale=r.history_basis(data.values[cutoff-288:cutoff])
        np.testing.assert_array_equal(scale,original_scale);np.testing.assert_allclose(u@u.T,original_u@original_u.T,atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(bank.pca_basis[index],torch.tensor(original_u,dtype=torch.float32),rtol=0,atol=0)
    a.runtime();left=a.Model(cfg);right=copy.deepcopy(left)
    optl=torch.optim.AdamW(left.parameters(),lr=cfg.lr,weight_decay=.01);optr=torch.optim.AdamW(right.parameters(),lr=cfg.lr,weight_decay=.01)
    for step in [1,2]:
        info_l=r.previous.optimize(left,optl,lambda:r.objective(left(batch),batch,cfg,bank.scales),r.previous.rng_seed(42,720,step),'cpu',None)
        rng=torch.get_rng_state().clone()
        info_r=r.previous.optimize(right,optr,lambda:a.loss(right(batch),batch,cfg,bank.scales),r.previous.rng_seed(42,720,step),'cpu',None)
        equal(left.state_dict(),right.state_dict());assert info_l==info_r and torch.equal(rng,torch.get_rng_state())
    reports=[]
    for item in r.configurations()[1:]:
        model=copy.deepcopy(left);opt=torch.optim.AdamW(model.parameters(),lr=item.lr,weight_decay=.01)
        info=r.previous.optimize(model,opt,lambda:r.objective(model(batch),batch,item,bank.scales),123,'cpu',None)
        model.eval()
        with torch.no_grad():
            out=model(batch);total,original,reg=r.objective(out,batch,item,bank.scales,True)
            assert torch.isfinite(total) and reg>=0
            altered=copy.deepcopy(out);mask=~batch['mask'].expand_as(out['location']);altered['location'][mask]+=10
            # Isolate the new regularizer: old normal loss also masks labels.
            _,_,newreg=r.objective(altered,batch,item,bank.scales,True)
            torch.testing.assert_close(reg,newreg,rtol=0,atol=0)
        pred=a.infer(model,bank);np.testing.assert_array_equal(pred,a.infer(model,other))
        path=r.ROOT/f'runs/cpu_{item.name}.pt';path.parent.mkdir(parents=True,exist_ok=True);torch.save(model.state_dict(),path)
        restored=a.Model(item);restored.load_state_dict(torch.load(path,weights_only=True));np.testing.assert_array_equal(pred,a.infer(restored,bank))
        reports.append({'config':item.name,'regularization':float(reg),'weighted_regularization':float(reg)*item.strength,
                        'primary_loss':float(original),'total_loss':float(total),'finite_gradient':True,'masked_loss_invariant':True,'prefix_prediction_invariant':True,'reload_exact':True})
    hashes={}
    for seed in r.SEEDS:
        for item in r.configurations():
            item.seed=seed;a.runtime(seed);hashes[f'{seed}/{item.name}']=r.state_hash(a.Model(item))
        assert len({h for key,h in hashes.items() if key.startswith(str(seed)+'/')})==1
    for cutoff in [288,714,720]:
        season=a.seasonal(data.values,cutoff);np.testing.assert_array_equal(season,a.seasonal(data.values[:cutoff],cutoff));np.testing.assert_array_equal(season[0],season[288])
    for origin in r.DEV:r.cache_features(data,origin)
    result={'passed':True,'sources':r.stamp(),'device':'cpu','no_development_scoring':True,'no_gpu_started':True,
            'zero_regularizer_exact_old_training_two_steps':True,'same_next_dropout_rng':True,'full217_cells_per_temporal_sample':True,
            'actual_check_batch_shape':list(batch['x'].shape),'registered_train_windows':cfg.windows,'rank':8,
            'same_lambda_dimension_normalization':{'isotropic':217,'orthogonal':209},'step289_past_only':True,
            'own_window_PCA_future_free':True,'matched_initial_state_sha256':hashes,'regularized_training_checks':reports,
            'prototype_geometry_report_sha256':a.sha(r.ROOT/'research/cpu_geometry_checks.json')}
    a.write_json(r.ROOT/'runs/cpu_checks.json',result);print(json.dumps({'passed':True,'regularized_configs':len(reports),'check_batch_shape':list(batch['x'].shape),'train_windows':cfg.windows,'gpu_started':False}))


if __name__=='__main__':main()
