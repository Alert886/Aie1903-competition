"""Label-swap construction of complementary attention partitions, without labels."""
from pathlib import Path
import sys
import importlib.util
import numpy as np
ROOT=Path(__file__).resolve().parent
P=ROOT.parent
sys.path.insert(0,str(P/"mechanism_round_20261020"))
import evaluation as ev
read,write,sha=ev.read,ev.write,ev.sha
spec=importlib.util.spec_from_file_location("_group_geometry",P/"foundation_groups_20261020/common.py")
prior=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
DEV,CONF=ev.DEV,ev.CONF
SEEDS=[42,1903,2026]
OLD=P/"foundation_subspace_20261020"
ANCHOR=P/"calibration_loadshape_20261018/runs/final/load_shape_balanced_exclude_MAE"
METHODS=["complement","sham"]
MAIN=["complement"]
EXCLUDES=[None,0,1,2,3,4]
NATIVE_METHODS=[f"{method}_s{seed}" for method in METHODS for seed in SEEDS[1:]]
CHECK_METHODS=["complement_s1903","sham_s1903"]
inputs=prior.inputs


def cost(labels,previous):
    return int(np.triu((labels[:,None]==labels[None,:])*previous,1).sum())


def rearrange(labels,previous,seed,greedy,steps=2000):
    labels=labels.copy()
    rng=np.random.default_rng(seed+100000)
    before=cost(labels,previous)
    predicted=before
    accepted=0
    for _ in range(steps):
        i,j=rng.integers(0,len(labels),2)
        a,b=labels[i],labels[j]
        if a==b:
            continue
        ma,mb=labels==a,labels==b
        delta=int(previous[i,mb].sum()-previous[i,ma].sum()+
                  previous[j,ma].sum()-previous[j,mb].sum()-2*previous[i,j])
        if greedy and delta>=0:
            continue
        labels[i],labels[j]=b,a
        predicted+=delta
        accepted+=1
    after=cost(labels,previous)
    assert after==predicted
    assert not greedy or after<=before
    return labels,dict(before=before,after=after,accepted=accepted,attempted=steps)


def groups(values,origin):
    ward=prior.groups(values,origin)["ward4"]
    initial={s:ward[np.random.default_rng(s).permutation(217)].copy() for s in SEEDS}
    out={}
    records={}
    for method in METHODS:
        first=initial[42]
        prev=(first[:,None]==first[None,:]).astype(np.int64)
        np.fill_diagonal(prev,0)
        for seed in SEEDS[1:]:
            labels,record=rearrange(initial[seed],prev,seed,method=="complement")
            name=f"{method}_s{seed}"
            out[name]=labels
            records[name]=record
            prev+=(labels[:,None]==labels[None,:])
            np.fill_diagonal(prev,0)
    return out,records


def guard():
    reg=read(ROOT/"source_registration.json")
    assert reg["protocol_sha256"]==sha(ROOT/"protocol.json")
    for name,h in reg["sources"].items():
        assert sha(P/name)==h,name
    ev.verify_baseline()
    return read(ROOT/"protocol.json")


def release():
    r=read(P/"mechanism_round_20261020/global_frozen.json")
    assert r["confirmation_authorized"]
    for n in ["common.py","protocol.json","source_registration.json","runs/frozen.json","confirm.py","confirm_native.py"]:
        path=ROOT/n
        assert sha(path)==r["files"][path.relative_to(P).as_posix()]


def point(root,method,o):
    path=root/f"runs/native/{method}/{o}.npy"
    meta=read(path.with_suffix(".json"))
    assert sha(path)==meta["sha256"]
    assert meta["source_registration_sha256"]==sha(root/"source_registration.json")
    raw=np.load(path,allow_pickle=False)
    assert raw.shape==(9,217,289) and np.isfinite(raw).all()
    return np.maximum(raw[4].T.astype(float),0.)


def design(o,method,control=False):
    if o not in DEV:
        release()
    g=ev.load(ev.BASE/f"{o}.npy")
    if control:
        return g,g[...,None]
    b=ev.load(ANCHOR/f"{o}.npy")
    joint=point(OLD,"joint",o)
    old=np.stack([point(OLD,f"matched_s{s}",o) for s in SEEDS]).mean(0)
    new=np.stack([point(OLD,"matched_s42",o),*[point(ROOT,f"{method}_s{s}",o) for s in SEEDS[1:]]]).mean(0)
    load=b/(b+1e6)
    old_c=np.clip(load*(old-joint),-.5*b,.5*b)
    new_c=np.clip(load*(new-joint),-.5*b,.5*b)
    np.testing.assert_array_equal(b+np.stack([old_c,b],-1)@np.array([.6,-.005]),g)
    d=np.clip(.6*(new_c-old_c),-.5*g,.5*g)
    return g,np.stack([d,g],-1)
