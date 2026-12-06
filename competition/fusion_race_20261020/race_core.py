"""Independent RACE-TF-inspired residual consensus; not the paper's learned Gate."""
from pathlib import Path
import os,sys,json,hashlib
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4')
sys.dont_write_bytecode=True
import numpy as np
from scipy.spatial.distance import cdist
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
sys.path.insert(0,str(P/'innovation_round_20261020'))
import evaluation as ev
G=ev.BASE;DEV=ev.DEV;CONF=ev.CONF;H=289;C=256;K=60;TOL=1e-8
MAIN='joint_clock_consensus'
METHODS=[MAIN,'context_clock_consensus','joint_clock_mean','shuffled_clock_consensus',
         'global_clock_mean','uncorrected','joint_h_consensus']
EXCLUDES=[None,0,1,2,3,4]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):
    p=Path(p);assert not p.exists(),str(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def memory_origins(o):return list(range(C,o-H+1,64))
def needed(origins):return sorted(set(origins)|{m for o in origins for m in memory_origins(o)})
def inputs(values,o):
    assert o>=C and len(values)>=o
    x=np.ascontiguousarray(values[o-C:o].T,dtype=np.float32)
    assert x.shape==(217,C) and np.isfinite(x).all() and (x>=0).all()
    return x
def guard():
    p=read(ROOT/'protocol.json');r=read(ROOT/'source_registration.json')
    assert r['protocol_sha256']==sha(ROOT/'protocol.json')
    for path,digest in r['sources'].items():assert sha(P/path)==digest,path
    assert p['data']==ev.Data().fingerprint
    ev.verify_baseline();return p,r
def forecast(o):
    p=ROOT/'runs/native'/f'{o}.npy';m=read(p.with_suffix('.json'))
    assert m['sha256']==sha(p) and m['protocol_sha256']==sha(ROOT/'protocol.json')
    assert m['source_registration_sha256']==sha(ROOT/'source_registration.json')
    a=np.load(p,allow_pickle=False);assert a.shape==(9,217,H) and np.isfinite(a).all()
    return np.maximum(a[4].T.astype(float),0.)
def descriptor(history,q):
    assert history.shape==(C,217) and q.shape==(H,217)
    mu=history.mean(0);sd=np.maximum(history.std(0),1.)
    ctx=((history-mu)/sd).T;future=((q-mu)/sd).T
    # Equal block contribution despite 256 versus289 coordinate counts.
    desc=np.concatenate([ctx/np.sqrt(C),future/np.sqrt(H)],axis=1)
    return desc,ctx/np.sqrt(C),np.maximum(history.mean(0),1.)
def phase_indices(o,m,clock=True):
    if clock:return (o-m+np.arange(H))%288
    return np.arange(H)
def robust_mask(rows):
    center=rows.mean(0);departure=(rows-center).mean(1)
    variability=(rows-center-departure[:,None]).std(1)
    def z(a):
        scale=1.4826*np.median(abs(a-np.median(a)))
        if scale<=1e-12:scale=float(a.std())
        return np.zeros_like(a) if scale<=1e-12 else (a-np.median(a))/scale
    anomaly=np.maximum(abs(z(departure)),np.maximum(z(variability),0.))
    keep=anomaly<=2.5;minimum=(len(rows)+1)//2
    if keep.sum()<minimum:
        keep[:]=False;keep[np.argsort(anomaly,kind='stable')[:minimum]]=True
    return keep,anomaly
def build(o,values=None,persist=False):
    """Every candidate residual has its complete future strictly before query o."""
    data=ev.Data();values=data.values if values is None else values
    memories=memory_origins(o);assert memories and max(memories)+H<=o
    q=forecast(o);desc,ctx,scale=descriptor(values[o-C:o],q)
    descriptors=[];contexts=[];residuals=[];scales=[];origins=[];cells=[]
    for m in memories:
        assert m+H-1<o
        qm=forecast(m);dm,cm,sm=descriptor(values[m-C:m],qm)
        descriptors.append(dm);contexts.append(cm);scales.append(sm)
        residuals.append(((values[m:m+H]-qm)/sm).T)
        origins.extend([m]*217);cells.extend(range(217))
    descriptors=np.concatenate(descriptors);contexts=np.concatenate(contexts)
    residuals=np.concatenate(residuals);scales=np.concatenate(scales)
    origins=np.array(origins);cells=np.array(cells);assert len(origins)>=K
    distances=cdist(desc,descriptors,'sqeuclidean');context_dist=cdist(ctx,contexts,'sqeuclidean')
    ids=np.argsort(distances,axis=1,kind='stable')[:,:K]
    ctxids=np.argsort(context_dist,axis=1,kind='stable')[:,:K]
    permutation=np.random.default_rng(42+o).permutation(len(origins))
    experts={};traces={}
    for method in METHODS:
        out=q.copy();records=[]
        for cell in range(217):
            if method=='uncorrected':continue
            chosen=np.arange(len(origins)) if method=='global_clock_mean' else (ctxids[cell] if method=='context_clock_consensus' else ids[cell])
            source=permutation[chosen] if method=='shuffled_clock_consensus' else chosen
            clock=method!='joint_h_consensus'
            indices=np.stack([phase_indices(o,int(origins[z]),clock) for z in source])
            aligned=np.take_along_axis(residuals[source],indices,axis=1)
            # Normalized residuals are re-scaled by the query's visible mean.
            # This is our fixed simplification, not the paper's exact scale clipping.
            if method in ['joint_clock_mean','global_clock_mean']:
                keep=np.ones(len(source),dtype=bool);anomaly=np.zeros(len(source))
            else:keep,anomaly=robust_mask(aligned)
            correction=scale[cell]*aligned[keep].mean(0)
            out[:,cell]=q[:,cell]+np.clip(correction,-.5*q[:,cell],.5*q[:,cell])
            if method in [MAIN,'joint_h_consensus']:
                records.append(dict(query_cell=cell,neighbors=[dict(origin=int(origins[z]),cell=int(cells[z]),
                    distance=float(distances[cell,j]),history_scale=float(scales[z]),query_scale=float(scale[cell]),
                    scale_multiplier=float(scale[cell]/scales[z]),phase_offset=int((o-origins[z])%288),
                    aligned_residual_indices=indices[i].tolist(),keep=bool(keep[i]),anomaly=float(anomaly[i])) for i,(j,z) in enumerate(zip(chosen,source))],
                    kept=int(keep.sum()),clock_indices_first_last=[int(indices[0,0]),int(indices[0,-1])]))
        assert np.isfinite(out).all() and (out>=0).all()
        experts[method]=out;traces[method]=records
    if persist:
        for method,out in experts.items():
            p=ROOT/'runs/experts'/method/f'{o}.npy';assert not p.exists();p.parent.mkdir(parents=True,exist_ok=True);np.save(p,out)
        write(ROOT/'runs/neighbors'/f'{o}.json',dict(origin=o,memory_origins=memories,
            cutoff_exclusive=o,complete_horizon=H,K=K,main=traces[MAIN],h_ablation=traces['joint_h_consensus'],
            descriptor_alignment='Original relative-h context and forecast; not phase-invariant retrieval.',
            example_cells_by_forecast_load=np.argsort(q.mean(0),kind='stable')[[0,108,216]].tolist(),
            protocol_sha256=sha(ROOT/'protocol.json'),source_registration_sha256=sha(ROOT/'source_registration.json')))
    return experts,traces
def design(o,method,control=False):
    g=ev.load(G/f'{o}.npy')
    if control:return g,g[...,None]
    q=ev.load(ROOT/'runs/experts'/method/f'{o}.npy')
    return g,np.stack([np.clip(q-g,-.5*g,.5*g),g],axis=-1)
