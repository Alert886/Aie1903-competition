"""Freeze the pure upgrade; test bounded transfer to the existing fusion."""
import argparse
from round07_state_lstm import ORIGINS
from round07_matched_lstm import OUT
from common import *

p=argparse.ArgumentParser();p.add_argument('--export',action='store_true');args=p.parse_args()
d=Data();reference=ROOT.parent/'reference'/TRACK
selection=read(ROOT.parent/'frozen_selection.json');assert selection['track']==TRACK
origins=ORIGINS+([1728] if args.export else []);new={};old={};fusion={}
for o in origins:
    old[o]=np.load(reference/'pure'/f'prediction_{o}.npy');fusion[o]=np.load(reference/'fusion'/f'prediction_{o}.npy')
    members=[np.load(OUT/'aux'/f's{s}'/str(o)/'prediction250.npy') for s in selection['seeds']]
    new[o]=.95*old[o]+.05*np.mean(members,axis=0)
def result(ps,ref):return compare([evaluate(d,o,ps[o]) for o in ORIGINS],[evaluate(d,o,ref[o]) for o in ORIGINS])
pure=result(new,old);assert qualifies(pure,6) and pure['metric_wins']==5
transfers=[]
for weight in [.25,.5,1.]:
    ps={o:fusion[o]+weight*np.clip(new[o]-old[o],-.05*fusion[o],.05*fusion[o]) for o in origins}
    c=result(ps,fusion);transfers.append(dict(weight=weight,comparison=c,qualifies=qualifies(c,6)))
    print('TRANSFER07',transfers[-1],flush=True)
report=dict(selection=selection,pure_vs_previous=pure,transfers=transfers,exposed_history=True,official_score=None)
rebuilt={o:reference/'rebuilt_old'/f'prediction_{o}.npy' for o in ORIGINS}
if all(path.exists() for path in rebuilt.values()):
    report['vs_rebuilt_old_pure']=result(new,{o:np.load(path) for o,path in rebuilt.items()})
if args.export:
    dest=ROOT/'submissions_20261102_round07';dest.mkdir(exist_ok=True)
    path=dest/'grid273_PURE_LSTM_STATE_AUX_5PCT.csv';csv(d,new[1728],path)
    f=pd.read_csv(path);assert f.shape==(289,CELLS+1) and f.columns.tolist()==['timestamp',*d.columns]
    assert pd.DatetimeIndex(pd.to_datetime(f.timestamp)).equals(d.timestamps[1728:])
    np.testing.assert_allclose(f[d.columns].to_numpy(),new[1728],rtol=1e-12,atol=1e-7)
    assert f.notna().all().all() and np.isfinite(f[d.columns].to_numpy()).all() and (f[d.columns]>=0).all().all()
    report.update(csv=path.name,sha256=sha(path),csv_verified=True)
    for o in origins:
        target=OUT/'selected';target.mkdir(exist_ok=True);np.save(target/f'prediction_{o}.npy',new[o])
    # A successful transfer must be explicitly reviewed and frozen before export.
    write(dest/'grid273_summary.json',report)
write(OUT/'transfer_summary.json',report)
print('PURE07',pure,flush=True)
