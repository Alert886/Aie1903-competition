"""CPU synthetic-data review; never reads experiment data/results or checkpoints."""
from pathlib import Path
from types import SimpleNamespace
import hashlib,json,sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent;TARGET=HERE.parents[1]/'lstm_shapelevel_next'
sys.path.insert(0,str(TARGET))
import shapelevel as m

def main():
    torch.set_num_threads(4);torch.manual_seed(1903);rng=np.random.default_rng(1903)
    t=np.arange(1728)[:,None];cells=np.linspace(1e5,2.3e6,217)[None,:]
    raw=cells*np.exp(.35*np.sin(2*np.pi*t/288)+.10*np.cos(2*np.pi*t/144)+.0001*t+rng.normal(0,.05,(1728,217)))
    time=np.arange(2017);clock=np.column_stack([np.sin(2*np.pi*time/288),np.cos(2*np.pi*time/288)]).astype('float32')
    data=SimpleNamespace(values=raw,clock=clock);decomposition=[]
    for cfg in m.configurations():
        for origin in [288,294,576,720]:
            shapes,deseason,level,future,changes=m.components(raw,origin,cfg)
            altered=raw.copy();altered[origin:]=9e12;other=m.components(altered,origin,cfg)
            assert all(np.array_equal(a,b) for a,b in zip((shapes,deseason,level,future,changes),other))
            assert shapes.shape==(288,217) and future.shape==(289,217) and np.array_equal(future[0],future[288])
            assert np.max(abs(shapes.mean(0)))<1e-12
            np.testing.assert_allclose(shapes+deseason,np.log1p(raw[origin-288:origin]),atol=1e-12)
            decomposition.append({'config':cfg.name,'origin':origin,'prefix_exact':True,'phase289_matches_phase1':True,'zero_mean_shape':True})
    training=[];cutoff=720
    for expert in ['log','mean','gate']:
        cfg=m.Config(name='review_'+expert,anchor='shrunk',expert=expert,smoothing=13)
        bank=m.Bank(data,cutoff,cfg,'cpu',True)
        assert bank.origins[-1]==cutoff and max(bank.origins[:-1])<cutoff
        ids=torch.tensor([0,len(bank.origins)//2,len(bank.origins)-2]);batch=bank.batch(ids)
        origins=np.array(bank.origins)[ids.numpy()];grid=origins[:,None]+np.arange(289)
        assert np.array_equal(batch['mask'].squeeze(1).numpy(),grid<cutoff)
        assert np.all(batch['weight'].squeeze(1).numpy()[grid>=cutoff]==0)
        true=grid<cutoff
        y=batch['y'].transpose(1,2).numpy()
        np.testing.assert_allclose(y[true],raw[grid[true]],rtol=1e-7)
        np.testing.assert_allclose(bank.rawscale.numpy(),raw[:cutoff].mean(0),rtol=1e-7)
        allgrid=np.array(bank.origins[:-1])[:,None]+np.arange(289);mask=allgrid<cutoff
        anchors=np.array([m.components(raw,o,cfg)[3] for o in bank.origins[:-1]])
        expected=np.mean(((np.expm1(anchors)[mask]-raw[allgrid[mask]])/bank.rawscale.numpy())**2)
        assert abs(expected-bank.scales['raw_normalized_mse'])<1e-12
        changed=SimpleNamespace(values=raw.copy(),clock=clock);changed.values[cutoff:]=1e13
        other=m.Bank(changed,cutoff,cfg,'cpu',True)
        for key in ['profile','deseason','level','anchor','level_features','rawscale','z','mu','sd']:
            assert torch.equal(getattr(bank,key),getattr(other,key))
        assert bank.scales==other.scales
        model=m.Model(cfg);output=model(batch);assert output['prediction'].shape==(3,217,289)
        loss=m.loss(output,batch,cfg,bank.scales);assert torch.isfinite(loss);loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
        model.eval();p=m.infer(model,bank);q=m.infer(model,other);assert np.array_equal(p,q)
        assert p.shape==(289,217) and np.isfinite(p).all() and (p>=0).all()
        training.append({'expert':expert,'cutoff':cutoff,'all_training_labels_strictly_before_cutoff':True,
                         'rawscale_prefix_mean_verified':True,'raw_mse_normalizer_independently_matched':True,
                         'masked_future_labels_zero_weight':True,'prefix_bank_and_predictions_exact':True,
                         'finite_forward_backward':True,'prediction_shape':list(p.shape)})
    result={'source_sha256':m.sha(TARGET/'shapelevel.py'),'inherited_bank_sha256':m.sha(TARGET.parent/'lstm_pure_next/pure_lstm.py'),
            'review_source_sha256':m.sha(__file__),'synthetic_only':True,'GPU_used':False,'CONF_or_result_files_read':False,
            'decomposition_checks':decomposition,'training_checks':training,
            'interpretation':'Causal means no values at/after the fold cutoff; training normalization fits the entire allowed prefix. Circular profile smoothing uses both ends of an already observed day, not future ground truth. Raw branch scale is a training-loss scale, not a future-data transform.'}
    (HERE/'shapelevel_source_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Passed',len(decomposition),'causal decomposition checks and',len(training),'CPU forward/backward, cutoff, raw normalization, step289 and prefix checks.')

if __name__=='__main__':main()
