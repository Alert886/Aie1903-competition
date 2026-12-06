"""Central-quantile Huber decisions replacing a fixed subspace increment."""
from pathlib import Path
import os,sys,json,hashlib
os.environ.setdefault("OPENBLAS_NUM_THREADS","4")
os.environ.setdefault("OMP_NUM_THREADS","4")
sys.dont_write_bytecode=True
import numpy as np
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
sys.path.insert(0,str(P/"mechanism_round_20261020"))
import evaluation as ev
G=ev.BASE;TARGET=ev.TARGET
B=P/"calibration_loadshape_20261018/runs/final/load_shape_balanced_exclude_MAE"
UPSTREAM=P/"foundation_subspace_20261020"
DEV=ev.DEV;CONF=ev.CONF;H=289;TOL=1e-8
NATIVE=["matched_s42","matched_s1903","matched_s2026","joint"]
METHODS=["local_iqr_huber","constant_relative_huber","central_mean"]
MAIN=["local_iqr_huber"];EXCLUDES=[None,0,1,2,3,4]
PROBS=np.linspace(.1,.9,81)
WEIGHTS=np.r_[.5,np.ones(79),.5]/80
read=ev.read;write=ev.write
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def guard():
    protocol=read(ROOT/"protocol.json");reg=read(ROOT/"source_registration.json")
    assert sha(ROOT/"protocol.json")==reg["protocol_sha256"]
    for name,h in reg["sources"].items():assert sha(P/name)==h,name
    for name,h in protocol["inputs"].items():assert sha(P/name)==h,name
    ev.verify_baseline();assert protocol["data"]==ev.Data().fingerprint
    return protocol

def native(origin):
    arrays=[];records=[]
    for name in NATIVE:
        path=UPSTREAM/"runs/native"/name/f"{origin}.npy"
        meta=read(path.with_suffix(".json"))
        assert sha(path)==meta["sha256"]
        assert meta["source_registration_sha256"]==sha(UPSTREAM/"source_registration.json")
        raw=np.load(path,allow_pickle=False).astype(float)
        assert raw.shape==(9,217,H) and np.isfinite(raw).all()
        arrays.append(raw.transpose(0,2,1))
        records.append(dict(method=name,path=path.relative_to(P).as_posix(),sha256=sha(path),
                            negative_values=int((raw<0).sum()),crossed_pairs=int((np.diff(raw,axis=0)<0).sum())))
    return np.stack(arrays),records

def quadrature(q):
    """81 fixed nodes over the central 80%; no extrapolation or inferred tails."""
    position=np.clip((PROBS-.1)*10,0,8)
    lower=np.minimum(position.astype(int),7);fraction=position-lower
    return q[:,lower]*(1-fraction[None,:,None,None])+q[:,lower+1]*fraction[None,:,None,None]

def huber_center(samples,delta,median):
    """Median-preserving root of expected clipped score; delta never fitted."""
    assert samples.shape[1]==81 and np.isfinite(samples).all() and (delta>0).all()
    w=WEIGHTS[None,:,None,None]
    score_at_median=np.sum(w*np.clip(median[:,None]-samples,-delta[:,None],delta[:,None]),axis=1)
    lo=samples[:,0].copy();hi=samples[:,-1].copy()
    for _ in range(48):
        mid=(lo+hi)/2
        derivative=np.sum(w*np.clip(mid[:,None]-samples,-delta[:,None],delta[:,None]),axis=1)
        lo=np.where(derivative<0,mid,lo);hi=np.where(derivative>=0,mid,hi)
    answer=(lo+hi)/2
    return np.where(abs(score_at_median)<=1e-13*np.maximum(delta,1.),median,answer)

def decisions(raw):
    original_medians=np.maximum(raw[:,4],0.)
    q=np.sort(np.maximum(raw,0.),axis=1)
    samples=quadrature(q)
    q25=(q[:,1]+q[:,2])/2;q75=(q[:,6]+q[:,7])/2
    iqr=q75-q25
    pooled_relative_scale=float(np.median(iqr/(q[:,4]+1.)))
    local=np.maximum(.5*iqr,1.)
    constant=np.maximum(.5*pooled_relative_scale*q[:,4],1.)
    centers={
        "local_iqr_huber":huber_center(samples,local,q[:,4]),
        "constant_relative_huber":huber_center(samples,constant,q[:,4]),
        "central_mean":np.sum(samples*WEIGHTS[None,:,None,None],axis=1)}
    return centers,original_medians,dict(pooled_relative_scale=pooled_relative_scale,
        local_cutoff_min=float(local.min()),local_cutoff_max=float(local.max()),
        constant_cutoff_min=float(constant.min()),constant_cutoff_max=float(constant.max()))

def replace_direction(g,old,centers,medians):
    load=old/(old+1e6)
    median_delta=np.clip(load*(medians[:3].mean(0)-medians[3]),-.5*old,.5*old)
    center_delta=np.clip(load*(centers[:3].mean(0)-centers[3]),-.5*old,.5*old)
    raw=.6*(center_delta-median_delta)
    return np.clip(raw,-.5*g,.5*g),raw

def build(origin,persist=False):
    raw,records=native(origin);centers,medians,scale=decisions(raw)
    g=ev.load(G/f"{origin}.npy");old=ev.load(B/f"{origin}.npy")
    replay=old+np.stack([np.clip(old/(old+1e6)*(medians[:3].mean(0)-medians[3]),-.5*old,.5*old),old],-1)@np.array([.6,-.005])
    np.testing.assert_array_equal(replay,g)
    directions={};trace={}
    for method,center in centers.items():
        d,unclipped=replace_direction(g,old,center,medians)
        directions[method]=d
        trace[method]=dict(final_clip_points=int(np.count_nonzero(d!=unclipped)),
            mean_direction=float(d.mean()),max_abs_direction=float(abs(d).max()))
        if persist:
            for folder,a in [("centers",center),("directions",d)]:
                path=ROOT/"runs"/folder/method/f"{origin}.npy"
                assert not path.exists();path.parent.mkdir(parents=True,exist_ok=True);np.save(path,a)
    if persist:write(ROOT/"runs/trace"/f"{origin}.json",dict(origin=origin,native=records,scale=scale,methods=trace,
        baseline_replay_exact=True,full_horizon=289,feature_function_has_no_future_truth_argument=True))
    return directions

def design(origin,method,control=False):
    g=ev.load(G/f"{origin}.npy")
    if control:return g,g[...,None]
    path=ROOT/"runs/directions"/method/f"{origin}.npy"
    d=np.load(path,allow_pickle=False);assert d.shape==g.shape and np.isfinite(d).all()
    return g,np.stack([d,g],-1)
