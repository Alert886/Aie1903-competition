"""Disagreement shrinkage and spectral projection of a frozen group correction."""
from pathlib import Path
import sys
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","4")
os.environ.setdefault("OMP_NUM_THREADS","4")
sys.dont_write_bytecode=True
import numpy as np
from scipy.fft import dct, idct

ROOT=Path(__file__).resolve().parent
P=ROOT.parent
sys.path.insert(0,str(P/"mechanism_round_20261020"))
import evaluation as ev
read,write,sha=ev.read,ev.write,ev.sha
DEV,CONF=ev.DEV,ev.CONF
OLD=P/"foundation_subspace_20261020"
ANCHOR=P/"calibration_loadshape_20261018/runs/final/load_shape_balanced_exclude_MAE"
SEEDS=[42,1903,2026]
MAIN=["signal_gate","agreement_gate","dct12","dct24","signal_dct12"]
CONTROLS=["uniform_shrink","uniform_boost"]
METHODS=MAIN+CONTROLS
EXCLUDES=[None,0,1,2,3,4]


def guard():
    reg=read(ROOT/"source_registration.json")
    assert reg["protocol_sha256"]==sha(ROOT/"protocol.json")
    for path,h in reg["sources"].items():
        assert sha(P/path)==h,path
    for path,h in reg["development_inputs"].items():
        assert sha(P/path)==h,path
    ev.verify_baseline()
    return read(ROOT/"protocol.json")


def release():
    path=P/"mechanism_round_20261020/global_frozen.json"
    record=read(path)
    assert record["confirmation_authorized"]
    for name in ["protocol.json","source_registration.json","runs/frozen.json","common.py","confirm.py"]:
        p=ROOT/name
        assert record["files"][p.relative_to(P).as_posix()]==sha(p),p


def point(method,origin):
    path=OLD/f"runs/native/{method}/{origin}.npy"
    meta=read(path.with_suffix(".json"))
    assert sha(path)==meta["sha256"]
    assert meta["source_registration_sha256"]==sha(OLD/"source_registration.json")
    raw=np.load(path,allow_pickle=False)
    assert raw.shape==(9,217,289) and np.isfinite(raw).all()
    return np.maximum(raw[4].T.astype(float),0.)


def lowpass(values,k):
    coeff=dct(values,axis=0,type=2,norm="ortho")
    coeff[k+1:]=0.
    return idct(coeff,axis=0,type=2,norm="ortho")


def transformed(deltas,anchor,method):
    mean=deltas.mean(0)
    variance=np.var(deltas,axis=0,ddof=1)/len(SEEDS)
    signal=mean**2/(mean**2+variance+(0.02*anchor)**2+1.)
    agreement=np.abs(np.sign(deltas).mean(0))**2
    if method=="signal_gate":
        return mean*signal
    if method=="agreement_gate":
        return mean*agreement
    if method=="dct12":
        return lowpass(mean,12)
    if method=="dct24":
        return lowpass(mean,24)
    if method=="signal_dct12":
        return lowpass(mean*signal,12)
    if method=="uniform_shrink":
        return np.zeros_like(mean)
    if method=="uniform_boost":
        return 2*mean
    raise ValueError(method)


def design(origin,method,control=False):
    if origin not in DEV:
        release()
    g=ev.load(ev.BASE/f"{origin}.npy")
    if control:
        return g,g[...,None]
    b=ev.load(ANCHOR/f"{origin}.npy")
    joint=point("joint",origin)
    members=np.stack([point(f"matched_s{s}",origin) for s in SEEDS])
    deltas=members-joint
    # Use the exact already-frozen mean order for the existing correction.
    original=members.mean(0)-joint
    target=transformed(deltas,b,method)
    load=b/(b+1e6)
    old_correction=.6*np.clip(load*original,-.5*b,.5*b)
    new_correction=.6*np.clip(load*target,-.5*b,.5*b)
    # Ensure the published reference is the exact predecessor being modified.
    expected=b+np.stack([np.clip(load*original,-.5*b,.5*b),b],-1)@np.array([.6,-.005])
    np.testing.assert_array_equal(expected,g)
    direction=np.clip(new_correction-old_correction,-.5*g,.5*g)
    return g,np.stack([direction,g],-1)
