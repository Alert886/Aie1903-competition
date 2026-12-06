"""Post-selection diagnostic: combine all-six-fold descriptive champions.

Explicitly not an independent validation or promotable main candidate. The main
Round27 gate instead uses causal source selection. This branch tests the user's
literal five-champion integration idea and records the selection dependence.
"""
import round27_gate as gate
from round27_data import *

def main():
    spec=read(OUT/'specialists.json');dest=OUT/'frozen_champions';(dest/'prepared').mkdir(parents=True,exist_ok=True)
    choices={t['task']:t['descriptive_source_ranking'][0]['name'] for t in spec['tasks']};d=Data()
    for o in ALL:
        a=load(o);preds=[a['b']]
        with np.load(OUT/f'candidate_pool/{o}.npz') as f:
            for task in TASKS:preds.append(f[task][...,spec['names'].index(choices[task])])
        p=np.stack(preds,-1);np.savez_compressed(dest/f'prepared/{o}.npz',b=a['b'],p=p,x=features(d,o,p),early=a['early'])
        if o==1728:
            for j,task in enumerate(TASKS):csv(d,p[...,j+1],OUT/f'submissions/cell30_R27_DESCRIPTIVE_BEST_{task}.csv')
    write(dest/'selection.json',dict(choices=choices,selection_origins=ORIGINS,post_selection=True,
        promotable=False,reason='Source identities selected on all six reported folds; no independent source selection validation',
        threshold_projection=dict(masked300k=300000,masked1m=1000000)))
    def local_load(o):
        with np.load(dest/f'prepared/{o}.npz') as f:return {k:f[k] for k in f.files}
    gate.OUT=dest;gate.load=local_load
    gate.CONFIGS=[c for c in gate.CONFIGS if c['mode']=='classifier'];gate.run()
    screen=read(dest/'gate_screen.json')
    for r in screen['rows']:
        r['numeric_acceptance_only']=r['promoted'];r['promoted']=False
        write(dest/'gates'/r['name']/'result.json',r)
    screen.update(post_selection=True,promotable=False);write(dest/'gate_screen.json',screen)
    print('FROZEN_CHAMPIONS27',choices,flush=True)

if __name__=='__main__':main()
