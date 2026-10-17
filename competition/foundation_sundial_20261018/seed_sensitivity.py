"""Fixed frozen coefficients with each saved sampling seed, diagnostic only."""
import sys
sys.dont_write_bytecode=True
import numpy as np
import fit_sundial as f
def main():
    frozen=f.frozen();assert frozen['selected'];conf=f.read(f.ROOT/'runs/confirmation.json');rows=[]
    for recipe in frozen['selected']:
        weight,cal=recipe['coefficients'];seedrows=[]
        for seed in [42,1903,2026]:
            pred={}
            for o in f.c.ALL+[1728]:
                q=np.load(f.ROOT/'runs/forecasts'/f"{recipe['structure']}_seed{seed}"/f'{o}.npy',allow_pickle=False);g=f.shared.array(f.G,o)
                pred[o]=g+weight*g/(g+1e6)*(q-g)+cal*g
            reports={ref:{group:f.report(pred,origins,base) for group,origins in [('development',f.c.DEV),('confirmation',f.c.CONF),('all',f.c.ALL)]} for ref,base in [('target',f.c.BASE),('published',f.G)]}
            seedrows.append(dict(seed=seed,**reports))
        pooled=next(row for row in conf['candidates'] if row['name']==recipe['name'])
        rows.append(dict(name=recipe['name'],coefficients=recipe['coefficients'],pooled_result=pooled['published']['all'],single_seed_diagnostics=seedrows,no_seed_promotion=True))
    f.write(f.ROOT/'runs/seed_sensitivity.json',dict(frozen_sha256=f.c.sha(f.ROOT/'runs/frozen.json'),confirmation_sha256=f.c.sha(f.ROOT/'runs/confirmation.json'),candidates=rows,diagnostic_only=True,selection_unchanged=True))
    print('SEED_SENSITIVITY_SAVED',len(rows))
if __name__=='__main__':main()
