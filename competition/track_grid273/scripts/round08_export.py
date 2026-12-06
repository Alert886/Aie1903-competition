"""Rebuild the frozen MAPE-only submission directly from full-data checkpoints."""
import torch
from common import *
import scratch_core as core
from round08_mape import OUT,ORIGINS,MAPEModel,infer

frozen=read(ROOT.parent/'round08_frozen.json');chosen=frozen['model']
assert chosen['family']=='lstm' and chosen['aggregate']=='geometric' and chosen['arm']=='mape_direct'
assert chosen['schedule']['1728']==1500
core.runtime(42);torch.use_deterministic_algorithms(True);data=Data();members=[]
for seed in chosen['seeds']:
    folder=OUT/'lstm/mape_direct'/f's{seed}'/'1728';checkpoint=torch.load(folder/'step1500.pt',weights_only=True)
    cfg=core.Config(**checkpoint['config']);bank=core.Bank(data,1728,cfg,'cuda',training=False);model=MAPEModel(cfg).cuda()
    model.load_state_dict(checkpoint['state_dict']);prediction=infer(model,bank)
    np.testing.assert_array_equal(prediction,np.load(folder/'prediction1500.npy'));members.append(prediction)
    del model,bank;torch.cuda.empty_cache()
final=np.exp(np.log(np.stack(members).clip(1e-12)).mean(0))
dest=ROOT/'submissions_20261102_round08_mape';dest.mkdir(exist_ok=True)
path=dest/'grid273_MAPE_ONLY_LSTM_GEO_3SEEDS.csv';csv(data,final,path);df=pd.read_csv(path)
assert df.shape==(289,274) and df.columns.tolist()==['timestamp',*data.columns]
assert pd.DatetimeIndex(pd.to_datetime(df.timestamp)).equals(data.timestamps[1728:])
assert df.notna().all().all() and np.isfinite(df[data.columns].to_numpy()).all() and (df[data.columns]>=0).all().all()
np.testing.assert_allclose(df[data.columns].to_numpy(),final,rtol=1e-12,atol=1e-7)
scores=[];reference=[]
for o in ORIGINS:
    step=chosen['schedule'][str(o)]
    p=np.exp(np.log(np.stack([np.load(OUT/'lstm/mape_direct'/f's{s}'/str(o)/f'prediction{step}.npy') for s in chosen['seeds']])).mean(0))
    scores.append(dict(origin=o,**evaluate(data,o,p)))
    reference.append(dict(origin=o,**evaluate(data,o,np.load(RUN/f'round07_matched_20261102/selected/prediction_{o}.npy'))))
np.testing.assert_allclose(np.mean([s['MAPE'] for s in scores]),chosen['mean_mape'],rtol=0,atol=1e-10)
report=dict(frozen=frozen,filename=path.name,sha256=sha(path),csv_verified=True,checkpoint_replay_exact=True,
    mean_mape=float(np.mean([s['MAPE'] for s in scores])),reference_mean_mape=float(np.mean([s['MAPE'] for s in reference])),
    scores=scores,reference_scores=reference,five_metric_comparison=compare(scores,reference),official_score=None,
    use='Grid273 MAPE-only; does not replace the balanced fusion or a final submission covering all five metrics.')
write(dest/'validation.json',report)
print('EXPORTED_MAPE',path.name,report['sha256'],report['mean_mape'],report['reference_mean_mape'],flush=True)
