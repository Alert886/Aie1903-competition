"""Confirm the frozen tail-gate settings with new LSTM seeds; test full fusion."""
from round10_joint_tail import blend
from round10_toto_tail import *

def main():
    d=Data();aa={o:load(o) for o in ALL}
    pool_folder=OUT/'floor_ensemble';pool_folder.mkdir(exist_ok=True)
    for o in ALL:
        step=250 if o<1008 else 1500
        members=[np.load(OUT/f'lstm/floor_exp/s{s}/{o}/prediction{step}.npy') for s in [42,1903,2026]]
        np.save(pool_folder/f'prediction_{o}.npy',np.exp(np.log(np.stack(members)).mean(0)))
    sources={
        'old_floor':{o:aa[o]['m'].clip(1) for o in ALL},
        'new_lstm':{o:np.load(OUT/'floor_ensemble'/f'prediction_{o}.npy') for o in ALL},
        'calibrated_old':{o:np.load(OUT/'calibration/matched_stage42_prior256_essTrue'/f'prediction_{o}.npy') for o in ALL}}
    configs=read(OUT/'joint_tail/result.json')['selections'];candidates=dict(sources);labels={k:dict(lstm=k,decoder=None) for k in sources}
    for src,ps in sources.items():
        for label,row in configs.items():
            cfg=row['config'];name=f'{src}_toto_{label}'
            candidates[name]={o:blend(ps[o],decide(*parameters(aa[o]['q'],'positive_fit'),cfg['scale'],cfg['bias']),cfg['up'],cfg['down']) for o in ALL}
            labels[name]=dict(lstm=src,decoder=cfg)
    refs=[evaluate(d,o,aa[o]['m']) for o in ORIGINS];rows=[]
    for name,ps in candidates.items():
        scores=[evaluate(d,o,ps[o]) for o in ORIGINS];c=compare(scores,refs)
        r=dict(name=name,definition=labels[name],mean_mape=float(np.mean([s['MAPE'] for s in scores])),comparison=c,scores=scores,
            qualifies=qualifies(c,6),all_five=c['metric_wins']==5 and c['fold_wins']>3 and c['worst_regression']<=2,
            mape_fold_wins=sum(s['MAPE']<r['MAPE'] for s,r in zip(scores,refs)))
        rows.append(r);folder=OUT/'candidates'/name;folder.mkdir(parents=True,exist_ok=True)
        for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
    selected=min([r for r in rows if r['all_five']],key=lambda r:r['mean_mape']);aggressive=min(rows,key=lambda r:r['mean_mape'])
    # Preserve Round09 learned coefficients and change only the terminal
    # tiny-flow expert. This isolates the specialist's transfer value.
    robust={o:np.load(ROOT.parent/'round09_20261102/constrained_robust_minimax/shrink1'/f'prediction_{o}.npy') for o in ALL}
    fusion_ref={o:np.load(ROOT.parent/'round09_20261102/selected'/f'prediction_{o}.npy') for o in ALL}
    fscores=[evaluate(d,o,fusion_ref[o]) for o in ORIGINS];frows=[]
    for name in ['old_floor','new_lstm','calibrated_old',selected['name'],aggressive['name']]:
        ps={}
        for o in ALL:
            b=aa[o]['b'];u=b+.5*(robust[o]-b)+.5*aa[o]['delta'];w=1/(1+(b/1000)**4)
            ps[o]=np.maximum((1-w)*u+w*candidates[name][o],0)
        scores=[evaluate(d,o,ps[o]) for o in ORIGINS];c=compare(scores,fscores)
        row=dict(name=name,comparison=c,scores=scores,qualifies=qualifies(c,6),all_five=c['metric_wins']==5 and c['fold_wins']>3 and c['worst_regression']<=2)
        frows.append(row);folder=OUT/'full_transfer'/name;folder.mkdir(parents=True,exist_ok=True)
        for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
    write(OUT/'evaluation.json',dict(rows=rows,selected_specialist=selected,aggressive_specialist=aggressive,full_transfer=frows,source=sha(__file__),exposed_history=True))
    print('SPECIALIST10',selected,flush=True);print('AGGRESSIVE10',aggressive['name'],aggressive['mean_mape'],flush=True)
    print('FULL10',[(r['name'],r['comparison']) for r in frows],flush=True)

if __name__=='__main__':main()
