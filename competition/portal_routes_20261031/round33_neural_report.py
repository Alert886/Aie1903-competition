"""Forward-only checkpoint selection; report every branch without selecting on outer scores."""
from round33_protocol import *
from round33_reassess import frozen_pool, RECIPES
import csv

def main():
    y,_,_=data();base=anchor();secondary=anti();pool=frozen_pool()
    done=read(OUT/'neural/complete.json');study=read(OUT/'neural_study.json')
    assert done['identity']['source_sha256']==study['source_sha256']
    assert done['identity']['data_sha256']==sha(ROOT/'data/cell30/cell_30_train.csv')
    for cfg in RECIPES:
        pool[cfg['name']]={o:np.load(OUT/f'candidates/{cfg["name"]}/prediction_{o}.npy') for o in ALL}
    rows=[];total=0.;checks=0
    for spec in study['architectures']:
        for seed in study['seeds']:
            for o in ALL:
                rec=read(OUT/f'neural/{spec}/s{seed}/{o}/complete.json')
                assert rec['last_training_label']<o and rec['checkpoint_reload_equal']
                if o==1008:assert rec['future_mutation_checked']
                total+=rec['seconds'];checks+=len(study['checkpoints'])
        for step in study['checkpoints']:
            pure={o:np.mean([np.load(OUT/f'neural/{spec}/s{s}/{o}/prediction{step}.npy') for s in study['seeds']],axis=0) for o in ALL}
            mixed={o:.75*base[o]+.25*pure[o] for o in ALL}
            name=f'fresh_{spec}_step{step}_mix025';pool[name]=mixed
            for label,ps in [(name,mixed),(name.replace('_mix025','_pure'),pure)]:
                rows.append(dict(name=label,vs_fixed_primary=evaluate(y,ps,base),vs_anti=evaluate(y,ps,secondary),
                    role='predeclared_branch_diagnostic_not_outer_selected'))
    final={};choices=[]
    for o in ALL:
        name,rec=select(o,y,pool,base)
        final[o]=pool[name][o];choices.append(rec)
        folder=OUT/'neural_forward_selected';folder.mkdir(exist_ok=True)
        np.save(folder/f'prediction_{o}.npy',final[o])
    policy=dict(name='neural_forward_selected',vs_fixed_primary=evaluate(y,final,base),vs_anti=evaluate(y,final,secondary))
    success=policy['vs_fixed_primary']['reaches_5pct_historical'] and all(policy['vs_anti']['pooled_gains'][k]>=0 for k in METRICS[:2])
    result=dict(rows=rows,policy=policy,selections=choices,meets_primary_5pct_and_anti_protection=success,
        training_runs=28,checkpoints_reloaded=checks,training_seconds=total,gpu_hours=total/3600,
        official_target_reached=False,automatic_submission=False,
        caveat='Frozen upstream experts and all historical labels were previously explored; strict new-layer evaluation is not a new blind test.')
    write(OUT/'neural_results.json',result)
    allrows=read(OUT/'results.json')['rows']+rows+[policy]
    table=[]
    for r in allrows:
        g=r['vs_fixed_primary']['pooled_gains'];a=r['vs_anti']['pooled_gains']
        table.append(dict(name=r['name'],MAE_gain_vs_early_rebuilt=g['MAE'],RMSE_gain_vs_early_rebuilt=g['RMSE'],
            MAE_gain_vs_anti=a['MAE'],RMSE_gain_vs_anti=a['RMSE'],both_metrics_better_windows=r['vs_fixed_primary']['both_metric_fold_wins'],
            five_pct_historical=r['vs_fixed_primary']['reaches_5pct_historical']))
    with (OUT/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    for row in table:print(row,flush=True)
    print('FINAL_CHOICES',[(r['origin'],r['selected']) for r in choices]);print('GPU_HOURS',total/3600)
    # No submission CSV is exported solely because an exploratory branch looks best.

if __name__=='__main__':main()
