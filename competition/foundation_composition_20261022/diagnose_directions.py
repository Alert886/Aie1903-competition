"""Read-only DEV zero-weight derivatives; no fits or candidate selection."""
import numpy as np
import composition as r
from fit import Score

def main():
    r.guard();rows=[]
    for method in r.METHODS:
        score=Score(method);v,j=score.calc(np.zeros(2));trace=[]
        for o in r.DEV:
            g,d=r.design(o,method);q=g+d[...,0]
            meta=r.read(r.native_path(method,o).with_suffix('.json'))
            native=np.load(r.native_path(method,o),allow_pickle=False)
            trace.append(dict(origin=o,bound_fraction=float(np.mean((q<=.5*g+1e-8)|(q>=1.5*g-1e-8))),
                max_relative_total_error=float(np.max(np.abs(q.sum(1)-g.sum(1))/np.maximum(g.sum(1),1.))),
                nonpositive_native_medians=int(np.count_nonzero(native[4]<=0)),native_sha256=meta['sha256']))
        rows.append(dict(method=method,mean_ratio_direction_derivative=float(j[...,0].mean()),
            metric_direction_derivatives=dict(zip(r.ev.KEYS,j[...,0].mean(0).tolist())),traces=trace))
    r.write(r.ROOT/'runs/diagnostics_development.json',dict(type='fixed directions first-order at unchanged baseline; not new forecasts, expected gains, or search',
        rows=rows,CONF_read=False,source_sha256=r.sha(__file__)))
    for row in rows:print(row['method'],row['mean_ratio_direction_derivative'],row['metric_direction_derivatives'])

if __name__=='__main__':main()
