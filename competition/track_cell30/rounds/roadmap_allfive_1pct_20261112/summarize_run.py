"""A compact experiment index; keep distinct references and scopes explicit."""
import csv,json
from pathlib import Path

HERE=Path(__file__).resolve().parent
METRICS=['MAE','RMSE','MAPE','MAPE_ge_300000','MAPE_ge_1000000']

def read(path):return json.loads(path.read_text(encoding='utf-8'))

def main():
    rows=[]
    def add(batch,arm,scope,reference,gains,status,reason):
        values=list(gains.values()) if isinstance(gains,dict) else gains
        rows.append({'batch':batch,'arm':arm,'scope':scope,'reference':reference,**dict(zip([m+'_gain_pct' for m in METRICS],values)),
                     'status':status,'accepted_upgrade':False,'official_score':False,'reason':reason})
    for file,key,arm,ref in [('wiring_results.json','within_pair_effect_correct_vs_substituted','E02','same weekday head, substituted slots'),
                              ('median_results.json','single_factor','E06','saved probability_shrunk research proxy')]:
        j=read(HERE/'batch01'/file);add(1,arm,'three-window pooled',ref,j[key]['pooled']['gain_pct'],'rejected','per-window five-risk gate failed')
    j=read(HERE/'batch02/results.json')
    for arm,v in j['experiments'].items():add(2,arm,'three-window pooled','weekday-clock R81 control',v['paired']['pooled']['gain_pct'],'rejected','mixed risks or inactive cap')
    j=read(HERE/'batch03/results.json');add(3,'E05 recovered','three-window pooled','old R81 ULTRA',j['E05_substantial']['comparisons']['R81']['pooled']['gain_pct'],'legacy_reference_only','old model recovered, not new gain')
    add(3,'E11','three-window pooled','same37-point mixture, tails clamped',j['E11_native_vs_clamped']['pooled']['gain_pct'],'rejected','four risks regress')
    j=read(HERE/'batch04/results.json')
    for key,arm,ref in [('E12_periodic_vs_control','E12','weekday-clock R81 control'),('E13_probability_vs_original','E13','old Substantial'),('E14_guarded_vs_original','E14','old Substantial')]:
        add(4,arm,'three-window pooled',ref,j[key]['pooled']['gain_pct'],'rejected','five risks not jointly improved')
    for batch,path,key in [(5,'fit_results.json','arms'),(6,'selection.json','arms')]:
        j=read(HERE/f'batch{batch:02}'/path)
        for arm,v in j[key].items():
            gains={m:min(r[m] for r in v['fit_gains_pct'].values()) for m in METRICS}
            add(batch,arm,'minimum per metric over twoFIT windows','Substantial',gains,'rejected','numerical zero; no eligible FIT arm')
    j=read(HERE/'batch07/selection.json')['fit'];add(7,'visible labels','minimum per metric over twoFIT windows','Substantial',
        {m:min(r[m] for r in j['fit_gains_pct'].values()) for m in METRICS},'rejected','numerical zero; stopped before1439')
    for batch in (8,9):
        j=read(HERE/f'batch{batch:02}/selection.json');g=[min(v['gain_pct'][i] for v in j['fit'].values()) for i in range(5)]
        add(batch,'conditional risk fit','minimum per metric over twoFIT windows','Substantial',g,'rejected','strict solver status and minimumFIT failed')
    j=read(HERE/'batch10/selection.json');add(10,'pooled protocol diagnosis','pooled twoFIT; NOT acceptance','Substantial',j['pooled_fit_gain_pct'],'diagnosis_only','minimum below diagnostic1% threshold; old gate unchanged')
    j=read(HERE/'batch11/selection.json')
    for arm,v in j['arms'].items():add(11,arm,'minimum per metric over twoFIT windows','Substantial',
        {m:min(r[m] for r in v['fit_gains_pct'].values()) for m in METRICS},'rejected','minimumFIT and PFN matched increment failed')
    j=read(HERE/'batch12/selection.json');g=[min(v['gain_pct'][i] for k,v in j['fit'].items() if k.endswith('_source')) for i in range(5)]
    add(12,'joint19 Clarabel','minimum per metric over twoFIT windows','Substantial; R65/R81 constrained',g,'numerical_rejection','actualFIT>0.1%, strictoptimal absent; no1439')
    scs=HERE/'batch12/scs_replication/selection.json'
    if scs.exists():
        j=read(scs);g=[min(v['gain_pct'][i] for k,v in j['fit'].items() if k.endswith('_source')) for i in range(5)]
        add(12,'joint19 SCS replication','sameproblem, minimum per metric over twoFIT','Substantial; R65/R81 constrained',g,
            'requires_postfreeze' if j['eligible_before1439'] else 'numerical_or_performance_rejection','not a new algorithm or accepted upgrade')
    path=HERE/'EXPERIMENTS.csv'
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    state=read(HERE/'RUN_STATE.json')
    for batch in (10,11):state['completed_batches'].setdefault(str(batch),{})
    state['completed_batches']['10'].update({'kind':'protocol diagnosis only','minimum_pooled_FIT_gain_pct':.005150228310590865,'advance_to1439':False})
    j=read(HERE/'batch11/selection.json')
    state['completed_batches']['11']={'experiments':['E18 distribution estimator: 4fixedPFN fits and matched88tree quantile/mean models'],
        'PFN32_minFIT_pct':j['arms']['pfn32']['min_fit_gain_pct'],'PFN44_minFIT_pct':j['arms']['pfn44']['min_fit_gain_pct'],
        'performance_qualified':False,'three_reviews_complete':len(list((HERE/'batch11').glob('review_*.json')))==3,'remote_job_terminal':'complete','late1439_built_or_scored':False}
    state['completed_batches']['12']={'experiments':['S5 joint19 conditional physical-bound fit'],'Clarabel_strict_status':'optimal_inaccurate',
        'Clarabel_minFIT_pct':read(HERE/'batch12/selection.json')['minimum_source_FIT_gain_pct'],'reviews_status':'running',
        'SCS_replication_status':read(scs)['status'] if scs.exists() else 'running','accepted':False,'late1439_built_or_scored':False}
    state['accepted_upgrades']=0;state['official_submissions']=0;state['new_gpu_training']=False
    state['gpu_inference_completed']='4 new fixed offlinePFN fits/predictions on5090; existing backbone checkpoint, no new LoRA training'
    state['next_work']='Finish/inspect single SCS same-problem numerical replication, update only affected review evidence. If stricteligible, freezejoint19 and reconstruct required1439 components BEFORE scoring; otherwise keep original failure and do not retry unchanged bank/settings. No formal CSV or official submission before complete qualification.'
    (HERE/'RUN_STATE.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'experiment_rows':len(rows),'distinct_reference_scopes_explicit':True,'accepted_upgrades':0,'official_submissions':0,'SCS_completed':scs.exists()}))

if __name__=='__main__':main()
