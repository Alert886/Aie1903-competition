"""Recover frozen early Cell30 final_fusion, without refitting fusion coefficients."""
import os
os.environ['TRACK']='cell30'
from common import *
import dataclasses
OUT=ROOT.parent/'round27_cell30_20261103'
ORIGINS=[576,720,864,1008,1152,1439];ALL=ORIGINS+[1728]
ALLOW_RETRAINED=False

def train_missing():
    import pure_routes as pure
    configs={c.name:c for c in pure.configurations()}
    for o in [1728,*ORIGINS]:
        for seed in [42,1903,2026]:
            c=dataclasses.replace(configs['mid_mq_balanced075_bias025'],name='r2_mid_mq_balanced075_bias025',seed=seed)
            pure.train(c,o,(100,250,500,1000),'recovered_final')
        for name in ['shape_daily_gate_1','shape_shrunk_gate_1','shape_recent_gate_1']:
            pure.train(configs[name],o,(100,250,500),'recovered_final')
        reconstruct([o])

def replay_weights():
    import torch,pure_routes as pure
    d=Data();records=[]
    for o in ALL:
        paths=[RUN/f'recovered_final/r2_mid_mq_balanced075_bias025/s{s}/{o}/step1000.pt' for s in [42,1903,2026]]
        paths += [RUN/f'recovered_final/{name}/s42/{o}/step500.pt' for name in ['shape_daily_gate_1','shape_shrunk_gate_1','shape_recent_gate_1']]
        for path in paths:
            checkpoint=torch.load(path,weights_only=True);cfg=pure.Config(**checkpoint['config']);pure.core.runtime(cfg.seed)
            bank,model=pure.make(cfg,d,o,cache=False);model.load_state_dict(checkpoint['state_dict'])
            p=pure.prediction(model,bank,cfg);expected=np.load(path.parent/f'prediction{checkpoint["step"]}.npy')
            np.testing.assert_array_equal(p,expected);records.append(dict(path=path.relative_to(ROOT).as_posix(),exact=True))
            del bank,model;torch.cuda.empty_cache()
    write(OUT/'recovery/weight_replay.json',dict(checkpoints=len(records),records=records,scope='Rebuilt weights, not lost original weights'))
    print('RECOVERY_WEIGHT_REPLAY',len(records),flush=True)

def reconstruct(origins=ALL):
    d=Data();meta=read(OUT/'recovery/original_recipe.json');folder=OUT/'recovery';folder.mkdir(parents=True,exist_ok=True)
    for o in origins:
        with np.load(folder/f'inputs_{o}.npz') as f:a={k:f[k] for k in f.files}
        b=a['first'];pure=a['pure'];members=[a['chronos'],a['timesfm'],.5*(a['chronos']+a['timesfm']),pure]
        z=np.log1p(d.values[:o]);level=(z[-36:]-z[-324:-288]).mean(0)
        vol=np.log((np.diff(z[-72:],axis=0).std(0)+.05)/(np.diff(z[-360:-72],axis=0).std(0)+.05))
        u=z[-144:]-z[-144:].mean(0);v=z[-432:-288]-z[-432:-288].mean(0)
        per=(u*v).sum(0)/np.maximum(np.sqrt((u*u).sum(0)*(v*v).sum(0)),1e-8)
        dis=np.std(np.array([np.log1p(p) for p in members]),axis=0);sig=lambda x:1/(1+np.exp(-np.clip(x,-30,30)))
        reg=dict(level=np.broadcast_to(sig(level/.35),b.shape),volatility=np.broadcast_to(sig(vol/.7),b.shape),
            periodicity=np.broadcast_to((np.clip(per,-1,1)+1)/2,b.shape),disagreement=sig((dis-.15)/.15))
        sources={'member_timesfm':a['timesfm'],'member_exp_timesfm_variants_log1p_c1152_q45':a['timesfm_log']}
        for name in ['shape_daily_gate_1','shape_shrunk_gate_1','shape_recent_gate_1']:
            sources[f'member_pure_{name}_500']=np.load(RUN/f'recovered_final/{name}/s42/{o}/prediction500.npy')
        sources['member_finalist_r2_mid_mq_balanced075_bias025_step1000']=np.mean([
            np.load(RUN/f'recovered_final/r2_mid_mq_balanced075_bias025/s{s}/{o}/prediction1000.npy') for s in [42,1903,2026]],axis=0)
        dirs=[b*(2*reg[n.removeprefix('calibration_')]-1) if n.startswith('calibration_') else np.clip(sources[n]-b,-.5*b,.5*b) for n in meta['fusion_names']]
        p=np.maximum(b+np.einsum('hck,k->hc',np.stack(dirs,-1),np.array(meta['fusion_coefficients'],dtype='float64')),0)
        np.save(folder/f'prediction_{o}.npy',p)
        np.savez_compressed(folder/f'components_{o}.npz',**sources)
        if o==1728:
            ref=pd.read_csv(folder/'cell30_final_fusion_submission.csv').iloc[:,1:].to_numpy()
            check=dict(close=bool(np.allclose(p,ref,rtol=1e-5,atol=1e-4)),max_absolute=float(abs(p-ref).max()),
                mean_relative=float((abs(p-ref)/np.maximum(ref,1)).mean()),max_relative=float((abs(p-ref)/np.maximum(ref,1)).max()))
            write(folder/'formal_replay.json',check);print('FORMAL_REPLAY',check,flush=True)
        print('RECOVERED',o,flush=True)
    if all((folder/f'prediction_{o}.npy').exists() for o in ALL):
        ps=[np.load(folder/f'prediction_{o}.npy') for o in ORIGINS]
        refs=[]
        for o in ORIGINS:
            with np.load(folder/f'inputs_{o}.npz') as f:refs.append(f['first'])
        c=compare([evaluate(d,o,p) for o,p in zip(ORIGINS,ps)],[evaluate(d,o,p) for o,p in zip(ORIGINS,refs)])
        saved=meta['fusion_vs_reference']['all_6'];write(folder/'historical_replay.json',dict(recovered=c,original=saved,
            max_metric_gain_difference=float(max(abs(c['metric_gains'][k]-saved['metric_gains'][k]) for k in KEYS))))
        exact=read(folder/'formal_replay.json')['close']
        write(folder/'status.json',dict(recipe_restored=True,missing_models_retrained=True,original_csv_replayed=exact,
            candidate_name='early_recovered' if exact else 'early_rebuilt',original_scores_transferable=exact,
            original_missing_weights_recovered=False))
        assert exact or ALLOW_RETRAINED, 'Recovery differs from the preserved CSV; investigate before using it as the old model.'

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('command',choices=['train_missing','reconstruct','replay_weights']);p.add_argument('--allow-retrained',action='store_true')
    a=p.parse_args();ALLOW_RETRAINED=a.allow_retrained;globals()[a.command]()
