"""Include Sunday supervision using explicitly marked short-prefix features."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import grid273_hazard_peak_gpu as study
from experiment import sha

ANCHOR='median'

def features(values,parent,origin):
    p=np.ascontiguousarray(values[:origin],dtype=float)
    assert len(p)==origin and origin>=48
    n,g=p.shape;h=289;day=288;lead=np.arange(h);clock=(origin+lead)%day
    phase=2*np.pi*(clock-2)/day;shape=(h,g)
    fields=[np.broadcast_to(a[:,None],shape) for a in (lead/day,np.sin(phase),np.cos(phase),np.sin(2*phase),np.cos(2*phase))]
    observed_clock=np.arange(n)%day
    med=[];mean=[];micro=[];zero=[];high=[];inverse=[];tiny=[];small=[];peak=[];available=[]
    fallback_log=np.log1p(np.median(p,0))
    for tick in clock:
        dist=abs(observed_clock-tick);sub=p[np.minimum(dist,day-dist)<=6]
        ok=len(sub)>0
        available.append(float(ok))
        if not ok:sub=p
        med.append(np.log1p(np.median(sub,0)));mean.append(sub.mean(0))
        micro.append(((sub>0)&(sub<1000)).mean(0));zero.append((sub==0).mean(0));high.append((sub>=1e4).mean(0))
        inverse.append(np.where(sub>0,1./np.maximum(sub,1.),0.).mean(0))
        tiny.append(((sub>0)&(sub<=10)).mean(0));small.append(((sub>0)&(sub<=100)).mean(0));peak.append((sub>=1e6).mean(0))
    fields.extend(np.asarray(a) for a in (med,micro,zero,high,inverse))
    z=np.log1p(p);availability=[]
    for lag in (1,2,3):
        index=n-day*lag+lead%day;ok=index>=0
        fields.append(np.where(ok[:,None],z[np.maximum(index,0)],fallback_log))
        availability.append(np.broadcast_to(ok[:,None],shape).astype(float))
    for width in (12,72,day):
        sub=p[-width:];zz=np.log1p(sub)
        fields.extend(np.broadcast_to(a,shape) for a in (zz.mean(0),(sub==0).mean(0),((sub>0)&(sub<1000)).mean(0)))
    regional=np.zeros((n,int(parent.max())+1))
    for group in np.unique(parent):regional[:,group]=p[:,parent==group].sum(1)
    index=n-day+lead%day;ok=index>=0
    daily_parent=np.where(ok[:,None],regional[np.maximum(index,0)][:,parent],regional.mean(0)[parent])
    fields.extend([np.log1p(daily_parent),np.broadcast_to(np.log1p(regional[-24:].mean(0)[parent]),shape)])
    for width in (12,72,day):
        sub=p[-width:]
        fields.extend(np.broadcast_to(a,shape) for a in (((sub>0)&(sub<=10)).mean(0),(sub>=1e6).mean(0),np.log1p(sub).std(0)))
    fields.extend([np.array(tiny),np.array(small),np.array(peak)])
    for width in (1,6,24):fields.append(np.broadcast_to(np.log1p(p[-width:].mean(0)),shape))
    fields.extend(availability)
    fields.append(np.broadcast_to(np.asarray(available)[:,None],shape))
    fields.append(np.full(shape,min(n/day,3.)/3.))
    fields.append(np.log1p(np.asarray(mean)))
    x=np.stack(fields,-1).astype('f4')
    anchor=np.maximum(np.asarray(mean) if ANCHOR=='mean' else np.expm1(np.asarray(med)),1.).astype('f4')
    assert np.isfinite(x).all() and np.isfinite(anchor).all()
    return x,anchor

if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--anchor',choices=('median','mean'),required=True)
    extra,rest=parser.parse_known_args();ANCHOR=extra.anchor
    output=Path(rest[rest.index('--output')+1]);output.mkdir(parents=True,exist_ok=True)
    config=dict(anchor=ANCHOR,first_label=48,source_sha256=sha(Path(__file__)),
        training_dependency_sha256=sha(Path(study.__file__)))
    config_path=output/'coverage_config.json'
    if config_path.exists():assert json.loads(config_path.read_text())==config
    else:config_path.write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(method='Sunday supervision with short-prefix availability',anchor=ANCHOR,first_label=48,
        source_sha256=sha(Path(__file__)),training_dependency_sha256=sha(Path(study.__file__)))),flush=True)
    study.FIRST=48;study.build_features=features;study.__file__=__file__
    sys.argv=[sys.argv[0],*rest];study.main()
