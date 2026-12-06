"""Limit new-state risk corrections to supported forecast lead ranges."""
import round32_bursts as core
import round32_dense as dense
from round32_bursts import *
OUT=core.OUT/'horizon'

def run():
    d=Data();baseline=load();aa,packs=dense.prepare(d);inner_cache={};pred_cache={};cuts={}
    for o in ALL:
        unique=np.unique(packs[o]['t']);cut=int(unique[-len(unique)//3]);cuts[o]=cut
        v=validation_pack(d,baseline,aa,o,cut);inner_cache[o]=None
        if v is not None:
            folder=dense.OUT/'models/leaves7'/str(o)/'inner'
            models={p.stem:lgb.Booster(model_str=p.read_text(encoding='utf-8')) for p in folder.glob('*.txt')}
            part=dense.components(v,models,read(folder/'fit.json'),128)
            inner_cache[o]=(v,part)
        with np.load(dense.OUT/f'components/leaves7/{o}_s128.npz') as f:pred_cache[o]={k:f[k] for k in f.files}
    configs=[dict(name=f'first{h}_{kind}_a{amount}',horizon=h,kind=kind,amount=amount)
        for h,kind,amount in itertools.product([12,72],['median','dual'],[.5,1.])];rows=[]
    write(OUT/'protocol.json',dict(configs=configs,source=sha(__file__),automatic_submission=False))
    for cfg in configs:
        folder=OUT/'runs'/cfg['name'];folder.mkdir(parents=True,exist_ok=True);ps={m:{} for m in ['direct','guarded']};records=[]
        for o in ALL:
            part=pred_cache[o];b=baseline[o]['b'];correction=cfg['amount']*np.clip(action(part,'full',cfg['kind'])-action(part,'static',cfg['kind']),-.5*b,.5*b)
            correction[cfg['horizon']:]=0;p=np.maximum(0,b+correction);good=False;ratios=None
            if inner_cache[o] is not None:
                v,iv=inner_cache[o];vb=v['reference'];delta=cfg['amount']*np.clip(action(iv,'full',cfg['kind'])-action(iv,'static',cfg['kind']),-.5*vb,.5*vb)
                leads=np.rint(v['x'][:,0,13]*288).astype(int);delta[leads>=cfg['horizon']]=0
                vp=np.maximum(0,vb+delta);ratios=two(v['y'],vp,weights(v['t']))/two(v['y'],vb,weights(v['t']));good=bool((ratios<1).all())
            for mode,pred in [('direct',p),('guarded',p if good else b.copy())]:
                dest=folder/mode;dest.mkdir(exist_ok=True);np.save(dest/f'prediction_{o}.npy',pred);ps[mode][o]=pred
            records.append(dict(origin=o,cut=cuts[o],ratios=None if ratios is None else ratios.tolist(),accepted=good))
        row=dict(**cfg,records=records,**{m:assess(d,baseline,p) for m,p in ps.items()});rows.append(row);write(folder/'result.json',row)
    write(OUT/'screen.json',dict(rows=rows,complete=True));print('HORIZON32',len(rows),flush=True)

if __name__=='__main__':run()
