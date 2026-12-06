"""Share history features and saved model evaluations across nested frozen ensembles."""
from pathlib import Path
import argparse,importlib.util,sys,time
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;PARENT=HERE.parent
sys.path.insert(0,str(PARENT/'fusion_review_20261013'))
import predict_balanced as p
from predict_balanced_dense import additional_dense
from fast_pipeline import recurrent_batch
from gpu_tree import GPUForest
from finish import apply as original_apply
from support import enhanced
sys.path.insert(0,str(PARENT/'fusion_mean_next'))
import mean_run

MEAN='three_tree_cycle_5_p0.0'
CURRENT='log_quantile40_l15_n150_joint5'

class CompiledForest(GPUForest):
    def __init__(self,booster):
        super().__init__(booster)
        # Seven folds x four forests legitimately need several fixed-shape graphs.
        # The default eight-graph limit fails when auditing all folds in one process.
        torch._dynamo.config.recompile_limit=max(torch._dynamo.config.recompile_limit,64)
        self.kernel=torch.compile(self.tensor_predict,fullgraph=True,dynamic=False,mode='reduce-overhead')

    def tensor_predict(self,data):
        cell=data[:,12].long()[:,None]
        idx=torch.zeros((data.shape[0],self.feat.shape[0]),device=data.device,dtype=torch.long)
        rows=torch.arange(data.shape[0],device=data.device)[:,None]
        for _ in range(self.depth):
            f=self.feat[self.ids,idx]
            normal=data[rows,f].double()<=self.threshold[self.ids,idx]
            category=self.cats[self.ids,idx,cell]
            condition=torch.where(self.catflag[self.ids,idx],category,normal)
            idx=torch.where(condition,self.left[self.ids,idx],self.right[self.ids,idx])
        return self.values[self.ids,idx].sum(1)

    @torch.inference_mode()
    def predict(self,x):
        assert np.isfinite(x).all()
        cell=x[:,12];assert ((cell>=0)&(cell<217)&(cell==np.round(cell))).all()
        # Inputs are already float32; conversion to double occurs before comparing
        # original float64 thresholds, preserving exact split semantics.
        data=torch.as_tensor(x,device=self.device,dtype=torch.float32)
        return self.kernel(data).cpu().numpy()

def build(origin,compiled=False,device='cuda',verify=True):
    assert device=='cuda' or not compiled
    data=p.Data();history=data.values[:origin].copy()
    frozen=p.read_json(mean_run.ROOT/'runs/frozen.json')
    assert frozen['source_sha256']==p.sha(mean_run.ROOT/'mean_run.py')
    assert frozen['protocol_sha256']==p.sha(mean_run.ROOT/'protocol.json')
    recipe=next(r for r in frozen['selected'] if r['name']==MEAN)
    p.checked_recipe()
    qrecipe=next(r for r in p.read_json(p.DIVERSE/'runs/frozen.json')['selected'] if r['name']==CURRENT)
    spec=importlib.util.spec_from_file_location('original_bundle_predict',PARENT/'fusion_frontier/predict_candidate.py')
    previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
    old,entries=previous.load(origin,device)
    from research.model import decode
    first,saved,_=entries[0]
    for _,s,_ in entries:assert s['scaler']==saved['scaler']
    original_recipe=p.read_json(PARENT/'fusion_frontier/runs/frozen.json')['selection']['coefficients']
    reference=enhanced(origin)
    c,t=p.cache('chronos',origin),p.cache('timesfm',origin);rawp=.5*(c+t)
    past={o:p.raw(o) for o in {v[0] for v in p.matured(history,origin)[1].values()}}
    tree_files={
        'original':PARENT/f'fusion_frontier/runs/final_models/{origin}/tree.txt',
        'quantile':p.DIVERSE/f'runs/trees/log_quantile40_l15_n150/{origin}/model.txt',
        'linear':p.DIVERSE/f'runs/trees/linear_l1_l7_n150/{origin}/model.txt',
        'log':p.NEXT/f'runs/selected_tree/{origin}/log_l1_l7_n300.txt'}
    boosters={k:p.lgb.Booster(model_str=v.read_text(encoding='utf-8')) for k,v in tree_files.items()}
    tree_predict={}
    for k,booster in boosters.items():
        if device=='cuda':
            forest=(CompiledForest if compiled else GPUForest)(booster);tree_predict[k]=forest.predict
        else:tree_predict[k]=lambda x,model=booster:model.predict(x,num_threads=4)
    weight=p.NEXT/f'runs/neural/{p.NEURAL}/seed42/{origin}/step0600.pt'
    checkpoint=torch.load(weight,map_location='cpu',weights_only=False)
    assert checkpoint['identity']['code']==p.neural.code_hash() and checkpoint['identity']['data']==data.fingerprint
    assert checkpoint['identity']['origin']==origin
    cfg=p.neural.Config(**checkpoint['config']);cycle_model=p.neural.Model(cfg).to(device)
    cycle_model.load_state_dict(checkpoint['state_dict']);cycle_model.eval()
    def features(h):
        x=p.base_features(h,origin,c,t)
        return x,additional_dense(h,origin,x,rawp,past)
    if verify:
        from cpu_models import features as previous_features
        from trees import extra
        x,fx=features(history)
        np.testing.assert_array_equal(x,previous_features(history,origin));np.testing.assert_array_equal(fx,extra(history,origin))
        changed=data.values.copy();changed[origin:]=123456789
        xx,ff=features(changed[:origin]);np.testing.assert_array_equal(x,xx);np.testing.assert_array_equal(fx,ff)
        for k,booster in boosters.items():
            xx=x if k=='original' else fx;flat=xx.reshape(-1,xx.shape[-1])
            np.testing.assert_allclose(tree_predict[k](flat),booster.predict(flat,num_threads=4),rtol=1e-11,atol=1e-11)
        b=recurrent_batch(data,origin,first.cfg,saved['scaler'],device)
        from research.data import Bank
        reference_batch=Bank(data,origin,first.cfg,device,saved['scaler'],True).batch(torch.arange(217,device=device),True)
        for k in b:assert torch.equal(b[k],reference_batch[k]),k
    def run(mode='mean'):
        x,fx=features(history)
        b=recurrent_batch(data,origin,first.cfg,saved['scaler'],device)
        with torch.inference_mode():
            lstm=np.mean([decode(m(b).float(),b,m.cfg).cpu().numpy().T.astype('float64') for m,_,_ in entries],axis=0)
            neural=torch.expm1(cycle_model(p.batch(data,origin,cfg,device)).clamp(0,23)).squeeze(0).T.double().cpu().numpy()
        trees={}
        keys=['original','quantile'] if mode=='current' else ['original','quantile','linear','log']
        for k in keys:
            xx=x if k=='original' else fx;delta=tree_predict[k](xx.reshape(-1,xx.shape[-1])).reshape(289,217)
            trees[k]=np.maximum((rawp+1)*(1+np.clip(delta,-.6,1))-1,0) if k=='linear' else np.maximum(np.expm1(np.log1p(rawp)+np.clip(delta,-1,1)),0)
        strong=original_apply(reference,trees['original'],lstm,original_recipe)
        current=p.combine(strong,trees['quantile'],neural,qrecipe)
        if mode=='current':return current
        inp={**trees,'neural':neural};members,count=mean_run.STRUCTURES[recipe['structure']]
        groups=p.hats(current) if count==5 else np.eye(3)[np.digitize(current,[3e5,1e6])]
        columns=[];names=[]
        for member in members:
            delta=np.expm1(np.log1p(current)+np.clip(np.log1p(inp[member])-np.log1p(current),-np.log(1.5),np.log(1.5)))-current
            for j in range(count):columns.append(delta*groups[...,j]);names.append(f'{member}_load{j}')
        for j in range(5):columns.append(current*p.hats(current)[...,j]);names.append(f'calibration_load{j}')
        assert names==recipe['feature_names']
        return np.maximum(current+np.stack(columns,-1)@np.asarray(recipe['coefficients']),0)
    return run,old,{'trees':{k:p.sha(v) for k,v in tree_files.items()},'cycle_weight':p.sha(weight)}

def expected(origin):
    if origin==1728:return np.load(mean_run.ROOT/f'runs/final_predictions/{MEAN}.npy')
    return np.load(mean_run.ROOT/f'runs/{"development" if origin in p.DEV else "confirmation"}/{MEAN}/{origin}.npy')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['verify','benchmark','predict'])
    parser.add_argument('--compiled',action='store_true');parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--candidate',choices=['mean','current'],default='mean',help='Choose output forecast; verify and benchmark always cover both.')
    parser.add_argument('--origins',nargs='+',type=int,default=[1728]);parser.add_argument('--out',type=Path);a=parser.parse_args()
    assert not a.out or (a.mode=='predict' and a.origins==[1728]);torch.set_num_threads(4);start=time.perf_counter();rows=[]
    for origin in a.origins:
        begin=time.perf_counter();run,old,weights=build(origin,a.compiled,a.device);pred=run()
        if a.device=='cuda':torch.cuda.synchronize()
        ref=expected(origin);np.testing.assert_allclose(pred,ref,rtol=2e-4 if a.device=='cpu' else 3e-6,atol=1 if a.device=='cpu' else .1)
        current=run('current');current_ref=mean_run.load(origin)['current']
        np.testing.assert_allclose(current,current_ref,rtol=2e-4 if a.device=='cpu' else 3e-6,atol=1 if a.device=='cpu' else .1)
        row={'origin':origin,'max_abs_difference':float(abs(pred-ref).max()),'current_max_abs_difference':float(abs(current-current_ref).max()),'cold_with_verification_seconds':time.perf_counter()-begin,'weights':weights}
        if origin<1728:
            y=p.Data().values[origin:origin+289]
            row['numerical_metric_relative_difference']={}
            for name,prediction,reference in [('mean',pred,ref),('current',current,current_ref)]:
                actual=p.metrics(y,prediction);saved=p.metrics(y,reference)
                row['numerical_metric_relative_difference'][name]={k:actual[k]/saved[k]-1 for k in p.METRICS}
        if a.candidate=='current':pred=current
        if a.mode=='benchmark':
            import predict_shortlist
            reference_run,_,_=predict_shortlist.load('balanced',origin,a.device)
            if a.device=='cuda':torch.cuda.reset_peak_memory_stats()
            row.update(current_previous=p.measure(reference_run,a.device),current_shared=p.measure(lambda:run('current'),a.device),new_mean=p.measure(run,a.device))
            if a.device=='cuda':row['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated()
        rows.append(row);print('BUNDLE',origin,a.compiled,{k:v for k,v in row.items() if not isinstance(v,dict)},flush=True)
    result={'records':rows,'compiled':a.compiled,'device':a.device,'candidate':a.candidate,'elapsed_seconds':time.perf_counter()-start,
        'scope':'Complete per-call history features, saved tree/LSTM inference and nested fusion. Foundation caches preloaded; foundation inference excluded.',
        'source_sha256':p.sha(__file__),'mean_frozen_sha256':p.sha(mean_run.ROOT/'runs/frozen.json')}
    if a.out:
        import pandas as pd
        assert not a.out.exists();data=p.Data();df=pd.DataFrame(pred,columns=data.columns);df.insert(0,'timestamp',data.timestamps[1728:])
        assert pred.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all()
        a.out.parent.mkdir(parents=True,exist_ok=True);df.to_csv(a.out,index=False)
        result['output']={'sha256':p.sha(a.out),'submitted':False}
    p.write_json(HERE/f'runs/bundle_{a.mode}_{a.device}_{"compiled" if a.compiled else "eager"}.json',result)

if __name__=='__main__':main()
