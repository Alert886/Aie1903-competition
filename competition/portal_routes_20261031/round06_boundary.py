"""Fixed local-state corrections with compact forecast-horizon support."""
from round06_protocol import *

ARMS=['last','median6','trend12','phase36','seasonal36','local_consensus']

def corrections(prefix,b):
    z=np.log1p(prefix);base=np.log1p(b);h=np.arange(289)
    short=np.maximum(1-h/72,0)**2;medium=np.maximum(1-h/144,0)**2
    last=z[-1];median=np.median(z[-6:],axis=0)
    # Extrapolate robust half-window centers to the first unobserved point.
    slope=(np.median(z[-6:],axis=0)-np.median(z[-12:-6],axis=0))/6
    trend=median+3.5*slope
    out={name:.5*short[:,None]*np.clip(level-base[0],-.5,.5) for name,level in [('last',last),('median6',median),('trend12',trend)]}
    phase=np.median(z[-36:]-base[252:288],axis=0)
    out['phase36']=.25*medium[:,None]*np.clip(phase,-.5,.5)
    innovations=[]
    for t in range(len(z)-36,len(z)):
        ix=np.arange(t-288,-1,-288);assert len(ix)>0
        innovations.append(z[t]-z[ix].mean(0))
    out['seasonal36']=.25*medium[:,None]*np.clip(np.median(innovations,axis=0),-.5,.5)
    out['local_consensus']=(out['last']+out['median6']+out['trend12'])/3
    assert all(np.all(a[144:]==0) for a in out.values())
    return out

def main():
    register();d=Data();out=OUT/'boundary';out.mkdir(exist_ok=True)
    write(out/'registration.json',dict(source=sha(__file__),arms=ARMS,local_weight=.5,phase_weight=.25,
        log_delta_cap=.5,compact_support=[72,144],exposed_history=True,no_validation_parameter_fitting=True))
    predictions={name:{} for name in ARMS};segments={name:[] for name in ARMS}
    for o in ORIGINS:
        b=baseline(o);deltas=corrections(d.values[:o],b)
        for name,delta in deltas.items():
            p=np.maximum(np.expm1(np.log1p(b)+delta),0);p[144:]=b[144:];predictions[name][o]=p
            if o<1728:
                segments[name].append(dict(origin=o,first72=compare([metrics(d.values[o:o+72],p[:72])],[metrics(d.values[o:o+72],b[:72])]),
                    remainder=compare([metrics(d.values[o+72:o+289],p[72:])],[metrics(d.values[o+72:o+289],b[72:])])))
    rows=[save('boundary/'+name,predictions[name],segments=segments[name]) for name in ARMS]
    write(out/'result.json',dict(rows=rows))

if __name__=='__main__':main()
