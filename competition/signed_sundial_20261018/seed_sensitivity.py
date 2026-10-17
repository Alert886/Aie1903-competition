"""Use each fixed sampling seed with unchanged recipe; never promote a seed."""
import sys
sys.dont_write_bytecode=True
import signed as f
import numpy as np
def main():
    frozen=f.frozen();assert (f.ROOT/'runs/confirmation.json').exists();rows=[]
    for recipe in frozen['selected']:
        for seed in [42,1903,2026]:
            pred={};records=[]
            for o in f.c.ALL+[1728]:
                path=f.ROOT/'runs/forecasts'/f"{recipe['structure']}_seed{seed}"/f'{o}.npy';q=np.load(path,allow_pickle=False);pub=f.shared.array(f.G,o);alpha,cal=recipe['coefficients'];pred[o]=pub+alpha*f.direction(pub,q)+cal*pub;records.append(dict(origin=o,path=path.relative_to(f.PROJECT).as_posix(),sha256=f.c.sha(path)))
            reports={ref:{group:f.report(pred,origins,base) for group,origins in [('development',f.c.DEV),('confirmation',f.c.CONF),('all',f.c.ALL)]} for ref,base in [('target',f.c.BASE),('published',f.G)]}
            rows.append(dict(name=recipe['name'],seed=seed,**reports,input_records=records,coefficients_unchanged=True,anchor_unchanged=True,diagnostic_only=True))
    f.write(f.ROOT/'runs/seed_sensitivity.json',dict(frozen_sha256=f.c.sha(f.ROOT/'runs/frozen.json'),rows=rows,seed_selection=False,default_remains_pooled384_median=True))
    print('SEED_SENSITIVITY_COMPLETE',len(rows))
if __name__=='__main__':main()
