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
    for batch in (13,14,15,16,18,22,23,26,28,29,31,33,34,35,36,37,38,39,40,41,42,43,44,45,46):
        path=HERE/f'batch{batch:02}/selection.json'
        if path.exists():
            selection=read(path)
            for arm,v in selection['arms'].items():
                qualified_choice=selection.get('chosen_before1439')==arm
                add(batch,arm,'minimum per metric over twoFIT windows','Substantial',
                    {m:min(r[m] for r in v['fit_gains_pct'].values()) for m in METRICS},'awaiting_late_validation' if qualified_choice else 'rejected',
                    'FIT choice only; no full or official qualification' if qualified_choice else 'below minimumFIT or matched increment; closed arm; no late1439')
    if (HERE/'batch17/selection.json').exists():
        j=read(HERE/'batch17/selection.json');v=j['new_pfn37']
        add(17,'membershipPFN37','minimum per metric over twoFIT windows','Substantial; frozenPFN32 matched control',
            {m:min(r[m] for r in v['fit_gains_pct'].values()) for m in METRICS},'rejected',
            'minimumFIT and matchedincrement below thresholds; no1439')
    if (HERE/'batch19/selection.json').exists():
        j=read(HERE/'batch19/selection.json');v=j['conditional']
        add(19,'conditional rank mass','minimum per metric over twoFIT windows','Substantial; frozen14global mass control',
            {m:min(r[m] for r in v['fit_gains_pct'].values()) for m in METRICS},'rejected',
            'minimumFIT and globalincrement below thresholds; no1439')
    if (HERE/'batch20/postfreeze/results.json').exists():
        j=read(HERE/'batch20/postfreeze/results.json');r=j['comparisons']['source']
        add(20,'fixed retained joint19 output','three-window pooled','Substantial; prospective numericalrevision',r['pooled']['gain_pct'],
            'rejected','1439 four risks regress; fixedcandidate closed, original12 failures unchanged')
    if (HERE/'batch21/selection.json').exists():
        j=read(HERE/'batch21/selection.json')
        for arm,v in j['arms'].items():
            add(21,arm,'minimum per metric over twoFIT windows','Substantial; predictive expected-risk projection',
                {m:min(row['gain_pct'][m] for row in v['reports']['source'].values()) for m in METRICS},'rejected',
                'true risk regression despite posterior constraints; no1439')
    if (HERE/'batch24/selection.json').exists():
        j=read(HERE/'batch24/selection.json');v=j['pooled']
        add(24,'balanced auxiliary latent head','minimum per metric over twoFIT windows','Substantial; frozen23 controls',
            {m:min(r[m] for r in v['fit_gains_pct'].values()) for m in METRICS},'rejected',
            'below minimumFIT and stronger frozen control; no1439')
    if (HERE/'batch25/selection.json').exists():
        j=read(HERE/'batch25/selection.json');late=HERE/'batch25/postfreeze/results.json'
        if late.exists():
            r=read(late)
            add(25,'joint39 paired residual','three-window pooled','Substantial; frozen39 coefficients',
                r['comparisons']['source']['pooled']['gain_pct'],
                'awaiting_reviews' if r['performance_gate_pass'] else 'rejected',
                'full per-window/source/legacy gates passed; reviews required' if r['performance_gate_pass'] else 'late full gate failed; bank closed')
        else:
            gains=[min(v['gain_pct'][i] for k,v in j['fit'].items() if k.endswith('_full_source')) for i in range(5)]
            add(25,'joint39 paired residual','minimum per metric over twoFIT windows','Substantial; head-off stress',gains,
                'awaiting_late_validation' if j['candidate_output_eligible'] else 'rejected','FIT is not full or official qualification')
    if (HERE/'batch27/selection.json').exists():
        j=read(HERE/'batch27/selection.json');v=j['nonlinear']
        add(27,'monotone per-risk calibration','minimum per metric over twoFIT windows','Substantial; frozen13scalar',
            {m:min(r[m] for r in v['fit_gains_pct'].values()) for m in METRICS},'rejected',
            'below minimumFIT and scalar; monotonicity only individual teacher, not signedblend')
    if (HERE/'batch30/selection.json').exists():
        j=read(HERE/'batch30/selection.json');v=j['matched_diagnostic']
        add(30,'matched11 diagnostic only','minimum per metric over twoFIT windows','Substantial; frozen old25composite',
            [min(row['gain_pct'][i] for key,row in v['reports'].items() if key.endswith('_source_all') and '_full_' in key) for i in range(5)],
            'diagnosis_only','never eligible as fallback; no1439scores')
        late=HERE/'batch30/postfreeze/results.json'
        if late.exists():
            r=read(late)
            add(30,'group-protected11','three-window pooled','Substantial; frozen protected weights',
                r['comparisons']['source']['pooled']['gain_pct'],'awaiting_reviews' if r['performance_gate_pass'] else 'rejected',
                'full gate result controls; matched cannot replace failedprotected')
    if (HERE/'batch32/selection.json').exists():
        j=read(HERE/'batch32/selection.json');v=j['cross_cell']
        add(32,'crossCell forecast ridge','minimum per metric over twoFIT windows','Substantial; frozen22own_only',
            {m:min(r[m] for r in v['fit_gains_pct'].values()) for m in METRICS},'rejected','zero joint gain; one fixed recipe closed')
    if (HERE/'batch38/selection.json').exists():
        j=read(HERE/'batch38/selection.json')
        add(38,'external public-domain component','six public scoreblocks; MAE/RMSE differentactions','publicAbilene frozenChronos,NOTCell30',
            [*j['public_pooled_gain_pct_mae_rmse'],None,None,None],'external_component_only',
            'public gains not official/local gains; raw3week holdout overlaps knowntrain day, sixfixedscoretargetsdisjoint')
    if (HERE/'batch46/selection.json').exists():
        j=read(HERE/'batch46/selection.json')
        if not j['performance_evaluated']:
            add(46,'persistent cross-Cell error factors','causal prefix activation only; no outer risk scoring',
                'fixed preregistered variance/persistence prerequisites',[None]*5,'mechanism_rejection_before_scoring',
                'Both prefix top3variance<.30 and leading-factorphi<.95; no new forecast or06FIT')
    rows.sort(key=lambda row:int(row['batch']))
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
    for batch in (13,14,15,16,18,22,23,26,28,29,31,33,34,35,36,37,38,39,40,41,42,43,44,45,46):
        folder=HERE/f'batch{batch:02}'
        if (folder/'selection.json').exists():
            j=read(folder/'selection.json')
            state['completed_batches'][str(batch)]={'arms_minFIT_gain_pct':{k:v['min_fit_gain_pct'] for k,v in j['arms'].items()},
                'performance_qualified':False,'three_reviews_complete':len(list(folder.glob('review_*.json')))==3,
                'recipe_closed':True,'late1439_built_or_scored':False,'accepted':False}
    state['accepted_upgrades']=0;state['official_submissions']=0;state['new_gpu_training']=False
    state['gpu_inference_completed']='4 new fixed offlinePFN fits/predictions on5090; existing backbone checkpoint, no new LoRA training'
    state['next_work']='Finish/inspect single SCS same-problem numerical replication, update only affected review evidence. If stricteligible, freezejoint19 and reconstruct required1439 components BEFORE scoring; otherwise keep original failure and do not retry unchanged bank/settings. No formal CSV or official submission before complete qualification.'
    if scs.exists():
        j=read(scs)
        state['completed_batches']['12']['SCS_actual_max_violation']=j['actual_max_violation']
        state['completed_batches']['12']['SCS_eligible']=j['eligible_before1439']
        if not j['eligible_before1439']:
            state['next_work']='Joint19 numerical family closed after failed Clarabel and single SCS replication; preserve both failures. Finish existing PFN37 membership job, then its fixedFIT gates and3reviews only; no1439/CSV/official from failed arms.'
    if (HERE/'batch17/native_job.json').exists():
        state['current_gpu_job']={'batch':17,'kind':'same offlinePFN recipe, membership37 vs frozen32 control',
            'registered':read(HERE/'batch17/native_job.json'),'terminal':read(HERE/'batch17/TERMINAL.json') if (HERE/'batch17/TERMINAL.json').exists() else 'running'}
    if (HERE/'batch17/selection.json').exists():
        j=read(HERE/'batch17/selection.json')
        state['completed_batches']['17']={'PFN37_minFIT_gain_pct':j['new_pfn37']['min_fit_gain_pct'],
            'matched_PFN32_increment_pp':j['minimum_FIT_increment_pp'],'new_GPU_fits':2,
            'performance_qualified':False,'three_reviews_complete':len(list((HERE/'batch17').glob('review_*.json')))==3,
            'recipe_closed':True,'late1439_built_or_scored':False,'accepted':False}
        state['gpu_inference_completed']='6 fixed offlinePFN fits/predictions completed on5090; public frozen backbone, no new LoRA training; both remote jobs terminal complete'
        state['next_work']='Finish affected independent reviews and sync complete rejected/partial evidence; no new qualified CSV or official submission. Joint19 numerical, perCell reliability, marginal mass calibration, endpoint bridge, shallow membership, PFN37 membership and jointloss recipes are closed. Any continuation needs a substantive new mechanism/input, not a seed/coefficient/temperature sweep of these families.'
    r12=list((HERE/'batch12').glob('review_*.json'))
    state['completed_batches']['12']['reviews_status']='finalized' if len(r12)==3 and all(read(p).get('review_finalized',False) for p in r12) else 'SCS terminal update pending'
    if (HERE/'batch19/selection.json').exists():
        j=read(HERE/'batch19/selection.json')
        state['completed_batches']['19']={'conditional_minFIT_gain_pct':j['conditional']['min_fit_gain_pct'],
            'global_control_increment_pp':j['minimum_FIT_increment_pp'],'new_multiclass_models':8,
            'performance_qualified':False,'three_reviews_complete':len(list((HERE/'batch19').glob('review_*.json')))==3,
            'recipe_closed':True,'late1439_built_or_scored':False,'accepted':False}
        state['next_work']='Finish19 reviews. Three reviewers are consulting on whether a prospective fixed-retained-parameter output-validation protocol is scientifically appropriate after strictoptimizer-status rejection. No protocol revision, late1439 reconstruction or newfit yet. Keep batch12 original/SCS failures and all performance thresholds; do not silently relabel or retry.'
    if (HERE/'batch20/postfreeze/results.json').exists():
        j=read(HERE/'batch20/postfreeze/results.json')
        state['completed_batches']['20']={'prospective_output_numerical_revision':True,'original12_not_reclassified':True,
            'new_late_teacher_fits':11,'source1439_gain_pct':j['comparisons']['source']['windows']['1439']['gain_pct'],
            'source_pooled_gain_pct':j['comparisons']['source']['pooled']['gain_pct'],'performance_qualified':False,
            'three_reviews_complete':len(list((HERE/'batch20').glob('review_*.json')))==3,'fixed_candidate_closed':True,'accepted':False}
    if (HERE/'batch21/selection.json').exists():
        j=read(HERE/'batch21/selection.json')
        state['completed_batches']['21']={'arms_minFIT_gain_pct':{k:v['minimum_source_FIT_gain_pct'] for k,v in j['arms'].items()},
            'new_fits':0,'performance_qualified':False,'three_reviews_complete':len(list((HERE/'batch21').glob('review_*.json')))==3,
            'late1439_built_or_scored':False,'recipe_closed':True,'accepted':False}
        import numpy as np
        changed={}
        with np.load(HERE/'batch12/fit_inputs.npz',allow_pickle=False) as before,np.load(HERE/'batch21/fit_predictions.npz',allow_pickle=False) as after:
            for arm in j['arms']:
                changed[arm]={str(o):{n:int(np.count_nonzero(after[f'{arm}_{o}_{n}']!=before[f'{o}_{n}'])) for n in ('source','R65','R81')} for o in (861,1150)}
        (HERE/'batch21/CLARIFICATIONS.json').write_text(json.dumps({'original_selection_counters':'internal alpha-space; tinypositive alpha can round to unchanged saved prediction',
            'actual_saved_output_changed_points':changed,'score_or_rejection_changed':False,
            'untriggered_tie_break_difference':'Plan mentions RMSE tie-break; archived selector implements onlyminimumFIT. Botharms ineligible, no choice or numerical output affected; recipeclosed, no rerun.'},ensure_ascii=False,indent=2),encoding='utf-8')
    if (HERE/'batch23/selection.json').exists():
        j=read(HERE/'batch23/selection.json')
        state['completed_batches']['23'].update({'new_head_parameters_each':15360,'new_GPU_head_fits':2,'backbone_trained':False,
            'validation_use_head':{k:v['use_head_by_prefix_validation'] for k,v in j['prefix_training'].items()},
            'head_increment_pp':j['head_increment_pp']})
        state['new_gpu_training']=True
        state['gpu_inference_completed']='7 PFN contextual fits plus2 trained15360parameter frozen-Cisco heads completed; no publicbackbone parameters updated'
    if (HERE/'batch24/native_job.json').exists():
        state['current_gpu_job']={'batch':24,'kind':'same frozenCisco head,187additional weekday entities, onlyaux encoding new',
            'registered':read(HERE/'batch24/native_job.json'),'terminal':read(HERE/'batch24/TERMINAL.json') if (HERE/'batch24/TERMINAL.json').exists() else 'terminal not yet fetched'}
        state['next_work']='Fetch existing registered24job, fixed outerFIT vs frozen23controls, then3reviews. No new1439/CSV/official unless allgates. Stages20-23 are closed failures; preserve partial evidence, no threshold/seed/loss/rank sweeps. Goal remains active and unachieved.'
    if (HERE/'batch24/selection.json').exists():
        j=read(HERE/'batch24/selection.json')
        state['completed_batches']['24']={'pooled_minFIT_gain_pct':j['pooled']['min_fit_gain_pct'],
            'new_GPU_head_fits':2,'performance_qualified':False,'recipe_closed':True,
            'three_reviews_complete':len(list((HERE/'batch24').glob('review_*.json')))==3,
            'late1439_built_or_scored':False,'accepted':False}
        state['gpu_inference_completed']='7 PFN contextual fits and4 small frozen-Cisco head fits completed through24; no backbone updated'
    if (HERE/'batch25/selection.json').exists():
        j=read(HERE/'batch25/selection.json');late=HERE/'batch25/postfreeze/results.json'
        r=read(late) if late.exists() else None
        state['completed_batches']['25']={'minimum_fullFIT_gain_pct':j['actual_minimum_source_fullFIT_gain_pct'],
            'minimum_head_off_FIT_gain_pct':j['actual_minimum_source_fallback_gain_pct'],
            'weights_frozen_before_late_work':(HERE/'batch25/FREEZE.json').exists(),
            'late1439_built_or_scored':r is not None,'performance_qualified':r['performance_gate_pass'] if r else False,
            'three_reviews_complete':len(list((HERE/'batch25').glob('review_*.json')))==3,'accepted':False}
        state['current_gpu_job']={'batch':25,'registered':read(HERE/'batch25/native_job.json') if (HERE/'batch25/native_job.json').exists() else None,
            'terminal':read(HERE/'batch25/TERMINAL.json') if (HERE/'batch25/TERMINAL.json').exists() else 'running'}
        state['next_work']='Frozen39 joint candidate: finish once-only1439 reconstruction and fullscore, then affected3reviews. No1439-driven refit. FIT .48925% is not official1% success.' if r is None else (
            'Complete affected3reviews and evaluate next prospective qualification step; no official1% claim from development windows.' if r['performance_gate_pass'] else
            'Joint39 fixed candidate failed late gate; close bank without weight/group/clip retry. Preserve partial evidence, complete3reviews and sync. Goal active and unachieved.')
        if r is not None:state['completed_batches']['25']['source1439_gain_pct']=r['comparisons']['source']['windows']['1439']['gain_pct']
    if (HERE/'batch26/native_job.json').exists():
        state['current_gpu_job']={'batch':26,'registered':read(HERE/'batch26/native_job.json'),
            'terminal':read(HERE/'batch26/TERMINAL.json') if (HERE/'batch26/TERMINAL.json').exists() else 'running'}
        state['next_work']='Finish registered full289 direct-point-risk job: joint/role matched4smallhead fits with zero learned feedback. Score frozen paired5 FIT once,3reviews; no1439 unless qualified. Closed25 not retuned; partial pooled gains not accepted.'
    if (HERE/'batch26/selection.json').exists():
        j=read(HERE/'batch26/selection.json')
        state['completed_batches']['26'].update({'new_head_parameters_each':5925,'new_GPU_head_fits':4,
            'chosen_before1439':j['chosen_before1439'],'role_increment_pp':j['role_increment_pp'],
            'recipe_closed':not j['eligible_before1439']})
        state['gpu_inference_completed']='7 PFN contextual fits plus9 small frozen-Cisco head fits completed through26; no backbone parameters updated'
        state['next_work']='Freeze qualified26choice before any1439 reconstruction; three independent reviews required.' if j['eligible_before1439'] else 'Direct-point26recipe failed FIT; no1439, close both fixed arms, finish3reviews and sync. Goal active, no accepted upgrade or official submission.'
    if (HERE/'batch27/selection.json').exists():
        j=read(HERE/'batch27/selection.json')
        state['completed_batches']['27']={'nonlinear_minFIT_gain_pct':j['nonlinear']['min_fit_gain_pct'],
            'scalar_increment_pp':j['nonlinear_increment_pp'],'performance_qualified':False,'recipe_closed':True,
            'three_reviews_complete':len(list((HERE/'batch27').glob('review_*.json')))==3,'late1439_built_or_scored':False,'accepted':False}
    if (HERE/'batch28/selection.json').exists():
        j=read(HERE/'batch28/selection.json');state['completed_batches']['28'].update({'new_tree_fits':20,'new_history_encodings':4,
            'matched07_bitwise_equal':j['matched07_bitwise_equal'],'latent_increment_pp':j['latent_increment_pp']})
    if (HERE/'batch29/native_job.json').exists():
        state['current_gpu_job']={'batch':29,'registered':read(HERE/'batch29/native_job.json'),
            'terminal':read(HERE/'batch29/TERMINAL.json') if (HERE/'batch29/TERMINAL.json').exists() else 'running'}
        state['next_work']='Finish registered29frozen-model OOF-error-stream forecasts; absolute/relative representations fixed before scores. NativeCisco/latent/monotone recipes26-28 closed; no same-family sweep, no Sunday or1439 access. Goal remains unmet.'
    if (HERE/'batch29/selection.json').exists():
        j=read(HERE/'batch29/selection.json');state['completed_batches']['29'].update({'chosen_before1439':j['chosen_before1439'],
            'new_frozen_error_forecast_paths':4,'new_trained_models':0,'recipe_closed':not j['eligible_before1439']})
        state['next_work']='Freeze eligible29arm before1439 and3reviews; no official qualification yet.' if j['eligible_before1439'] else 'Both29error-stream arms failed FIT, close without representation/scale retries; finish3reviews and sync. Goal active and unmet.'
    if (HERE/'batch30/selection.json').exists():
        j=read(HERE/'batch30/selection.json');late=HERE/'batch30/postfreeze/results.json';r=read(late) if late.exists() else None
        state['completed_batches']['30']={'protected_minFIT_gain_pct':j['protected']['minimum_fullFIT_gain_pct'],
            'protected_min_group_gain_pct':j['protected']['minimum_group_gain_pct'],'matched_only_diagnostic':True,
            'old25weights_not_refit':True,'late1439_built_or_scored':r is not None,
            'performance_qualified':r['performance_gate_pass'] if r else False,
            'three_reviews_complete':len(list((HERE/'batch30').glob('review_*.json')))==3,'accepted':False}
        if r is not None:
            state['completed_batches']['30'].update({'source1439_gain_pct':r['comparisons']['source']['windows']['1439']['gain_pct'],
                'source_pooled_gain_pct':r['comparisons']['source']['pooled']['gain_pct'],'recipe_closed':not r['performance_gate_pass']})
        state['current_gpu_job']={'batch':30,'registered':read(HERE/'batch30/native_job.json') if (HERE/'batch30/native_job.json').exists() else None,
            'terminal':read(HERE/'batch30/TERMINAL.json') if (HERE/'batch30/TERMINAL.json').exists() else 'running'}
        state['next_work']='Finish once-only frozen protected1439score and3reviews; no matchedfallback.' if r is None else (
            'Protected30passed development gates; complete independent3reviews, no official1% claim yet.' if r['performance_gate_pass'] else
            'Protected30failed four1439risks; close without coefficient/group retries, complete3reviews and sync. Positive pooled metrics are not accepted gains. Goal remains active and unmet.')
    if (HERE/'batch31/native_job.json').exists():
        state['current_gpu_job']={'batch':31,'registered':read(HERE/'batch31/native_job.json'),
            'terminal':read(HERE/'batch31/TERMINAL.json') if (HERE/'batch31/TERMINAL.json').exists() else 'running'}
        state['next_work']='Finish31supervised H compression vs noH strong-parent NN control; entire latest source context held out.4small head fits, public backbone not loaded/updated. Only frozen FIT choice can trigger1439; no repeat of closed30protected weights.'
    if (HERE/'batch31/selection.json').exists():
        j=read(HERE/'batch31/selection.json');state['completed_batches']['31'].update({'new_GPU_small_head_fits':4,'parameters_each':6469,
            'control_history_branch_inactive':True,'latest_source_context_validation':True,'latent_increment_pp':j['latent_increment_pp'],
            'chosen_before1439':j['chosen_before1439'],'recipe_closed':not j['eligible_before1439']})
        state['gpu_inference_completed']='7 PFN contextual fits and13small frozen-feature heads through31; no publicbackbone weights updated.28used4history encodings;29used4error forecast paths and30oneadditional1439path.'
        state['next_work']='Freeze qualified31choice and sources before1439reconstruction, then fullgates and3reviews; no official1% claim.' if j['eligible_before1439'] else '31NNsource recipe failed both fixed arms; no1439, close without capacity/step/seed retries. Finish3reviews and sync; goal active and unmet.'
    if (HERE/'batch32/selection.json').exists():
        j=read(HERE/'batch32/selection.json');state['completed_batches']['32']={'crossCell_minFIT_gain_pct':j['cross_cell']['min_fit_gain_pct'],
            'own_only_increment_pp':j['cross_cell_increment_pp'],'new_small_regression_heads':300,'performance_qualified':False,
            'three_reviews_complete':len(list((HERE/'batch32').glob('review_*.json')))==3,'recipe_closed':True,'late1439_built_or_scored':False,'accepted':False}
    if (HERE/'batch33/native_job.json').exists():
        state['current_gpu_job']={'batch':33,'registered':read(HERE/'batch33/native_job.json'),
            'terminal':read(HERE/'batch33/TERMINAL.json') if (HERE/'batch33/TERMINAL.json').exists() else 'running'}
        state['next_work']='Finish33true joint217 vsjoint30 frozenChronos, a verified untested inputgroup gap in prior univariate217. NoPEFT/model/dependency download. Fixed4calls then FIT/3reviews; no1439 unlessmain eligible.'
    if (HERE/'batch33/selection.json').exists():
        j=read(HERE/'batch33/selection.json');state['completed_batches']['33'].update({'new_frozen_joint_predict_calls':4,
            'main_increment_pp':j['joint217_increment_pp'],'recipe_closed':not j['eligible_before1439'],'chosen_before1439':j['chosen_before1439']})
        state['next_work']='Freeze qualified33joint217 choice before1439; originalgates and3reviews, no official1% claim yet.' if j['eligible_before1439'] else '33truejoint217failed main FIT/controlgate; close without group-size/transform sweeps. Complete3reviews and sync; goal active and unmet.'
    if (HERE/'batch34/native_job.json').exists():
        terminal=read(HERE/'batch34/TERMINAL.json') if (HERE/'batch34/TERMINAL.json').exists() else None
        state['current_gpu_job']={'batch':34,'registered':read(HERE/'batch34/native_job.json'),'terminal':terminal if terminal else 'running'}
        state['completed_batches']['34']={'kind':'realChronosattentionLoRA, notexternalhead','isolated_dependency_install_only':['peft0.21.2'],
            'original2step_interface_smoke_status':terminal['status'] if terminal else 'running','final300step_models_completed':0,
            'external_FIT_scored':False,'performance_qualified':False,'performance_evaluated':False,'accepted':False,
            'original_failure_preserved':terminal is not None and terminal['status']=='failed'}
        if (HERE/'batch34/diagnostic02_job.json').exists():
            state['active_precision_diagnostic']={'registered':read(HERE/'batch34/diagnostic02_job.json'),
                'terminal':read(HERE/'batch34/diagnostic02/TERMINAL.json') if (HERE/'batch34/diagnostic02/TERMINAL.json').exists() else 'running',
                'new_training':False,'external_truth_used':False}
        state['next_work']='34original2step smoke failed in-memory vsmergedreload,0final300models/0FIT. Diagnose actualAccelerate precision wrapper using unchangedadapter, no tolerance relaxation. Preserve original failure, require evidence-based implementation repair before anynewtraining.'
    if (HERE/'batch34/repair01/native_job.json').exists():
        folder=HERE/'batch34/repair01';terminal=read(folder/'TERMINAL.json') if (folder/'TERMINAL.json').exists() else None
        state['current_gpu_job']={'batch':34,'actual_run':'repair01 canonicalFP32merged','registered':read(folder/'native_job.json'),'terminal':terminal if terminal else 'running'}
        state['completed_batches']['34'].update({'prospective_canonical_reference_revision':True,'original_unmerged_failures_not_reclassified':True,
            'engineering_smoke_total':2,'corrected_smoke':read(folder/'smoke/SMOKE.json') if (folder/'smoke/SMOKE.json').exists() else 'running',
            'same_smoke_adapter_tensors':read(folder/'smoke/LEARNING_IDENTITY.json') if (folder/'smoke/LEARNING_IDENTITY.json').exists() else 'notyetverified',
            'final300step_models_completed':terminal.get('final300_step_LoRA_fits',0) if terminal else 'running'})
        state['next_work']='Finish four predeclared300step attention-LoRA fits after canonical replay numericalcheck; originalfailurepreserved, no performance claim before fixedFIT.'
    if (HERE/'batch34/selection.json').exists():
        j=read(HERE/'batch34/selection.json');state['completed_batches']['34'].update({'arms_minFIT_gain_pct':{a:v['min_fit_gain_pct'] for a,v in j['arms'].items()},
            'external_FIT_scored':True,'performance_evaluated':True,'performance_qualified':False,'chosen_before1439':j['chosen_before1439'],
            'recipe_closed':not j['eligible_before1439'],'three_reviews_complete':len(list((HERE/'batch34').glob('review_*.json')))==3,'late1439_built_or_scored':False})
        state['gpu_inference_completed']='7 PFN contextual fits,13 small externalheads,4 final300step Chronos attention-LoRA fits; pretrainedbase tensors frozen but effectiveattention adapted.2 unscored LoRA interface smokes andno-training diagnostics separately recorded.'
        state['next_work']='Freeze qualified34choice before1439; no official1% claim.' if j['eligible_before1439'] else 'Both34fixedLoRAarms failed .1%FIT; close without loss/epoch/population/group-size retry, retainpartialcomponents. Complete3reviews andsync. Any continuation needs substantive newinformation/representation, notsamebank retuning; goal active andunmet.'
    if (HERE/'batch35/selection.json').exists():
        j=read(HERE/'batch35/selection.json');state['completed_batches']['35'].update({'new_frozen_predict_paths':4,
            'future_prior_increment_pp':j['future_prior_increment_pp'],'chosen_before1439':j['chosen_before1439'],
            'recipe_closed':not j['eligible_before1439'],'no_new_training':True})
        state['next_work']='35frozen future-prior conditioning failed; both arms closed, no1439. New36trains conditional input representation on aligned priorforecast episodes, not34loss/epoch retry.'
    if (HERE/'batch36/native_job.json').exists():
        state['current_gpu_job']={'batch':36,'registered':read(HERE/'batch36/native_job.json'),
            'terminal':read(HERE/'batch36/TERMINAL.json') if (HERE/'batch36/TERMINAL.json').exists() else 'running'}
        state['next_work']='Finish36fixed prior-conditioned training: 63variables,causal32/48fixedcut episodes,old300step loss unchanged,4fresh fits plusunscored2stepsmoke. SameFITselection/3reviews; no1439unlesseligible. Goal active,0accepted/0official.'
    if (HERE/'batch36/selection.json').exists():
        j=read(HERE/'batch36/selection.json');state['completed_batches']['36'].update({'new_attention_LoRA_fits':4,
            'matched_episode_draw_sequences_equal':j['matched_episode_draw_sequences_equal'],
            'trained_control_increment_pp':j['trained_control_increment_over_frozen34_35_pp'],
            'future_prior_increment_pp':j['future_prior_increment_over_trained_control_pp'],
            'chosen_before1439':j['chosen_before1439'],'recipe_closed':not j['eligible_before1439']})
        state['gpu_inference_completed']='8final300step attention-LoRA fits through36,13small externalheads,7PFNcontextualfits. 3unscored2stepLoRAinterfacechecks; original34failure/diagnostics preserved. Frozen35added4conditional paths.'
        state['next_work']='Freeze qualified36choice before1439 andfullgates/3reviews.' if j['eligible_before1439'] else '36fixedconditional recipe failedFIT; close without cut/horizon/covariate/loss/step retries. Finish3reviewsandsync.0accepted/0official; goalactiveandunmet.'
    if (HERE/'batch37/setup_job.json').exists():
        state['current_asset_setup']={'batch':37,'registered':read(HERE/'batch37/setup_job.json'),
            'terminal':read(HERE/'batch37/SETUP_TERMINAL.json') if (HERE/'batch37/SETUP_TERMINAL.json').exists() else 'running'}
        state['next_work']='Verified oldF16 never-ran publicassetgap: pin officialPathFM300M code/weight, probe currentAPIs withoutdata, acquire singlecheckpointonly.0accepted/0official; no reopening closed36.'
    if (HERE/'batch37/native_job.json').exists():
        state['current_gpu_job']={'batch':37,'registered':read(HERE/'batch37/native_job.json'),
            'terminal':read(HERE/'batch37/TERMINAL.json') if (HERE/'batch37/TERMINAL.json').exists() else 'running'}
        state['next_work']='Finish onefixed frozenPathFM300M native128trajectory recipe,2FITcalls+unscoredsame-streamreplay. Originalprefixes/gates,3reviews, no1439unlessqualified; runtimeunchangedandpublicweightSHAverified.'
    if (HERE/'batch37/selection.json').exists():
        j=read(HERE/'batch37/selection.json');state['completed_batches']['37'].update({'native_path_count':128,
            'new_public_weight_bytes':1179989948,'existing_dependencies_unchanged':True,'new_training':False,
            'increment_pp':j['increment_over_frozen_control_pp'],'chosen_before1439':j['chosen_before1439'],
            'recipe_closed':not j['eligible_before1439']})
        state['next_work']='Freeze eligible37choice beforeonce-only1439;fullgatesand3reviewsneeded, noofficial1%claim.' if j['eligible_before1439'] else '37newpublicasset fixedrecipe failedFIT; closewithout modelsize/sample/step/seed/context retries. Finish3reviewsandsync; goalactiveandunmet.'
    if (HERE/'batch38/native_job.json').exists():
        state['current_gpu_job']={'batch':38,'registered':read(HERE/'batch38/native_job.json'),
            'terminal':read(HERE/'batch38/TERMINAL.json') if (HERE/'batch38/TERMINAL.json').exists() else 'running'}
    if (HERE/'batch38/selection.json').exists():
        j=read(HERE/'batch38/selection.json');state['completed_batches']['38'].update({'new_public_domain300step_fits':1,
            'public_screen_passed':j['public_screen_passed'],'public_pooled_gain_pct_mae_rmse':j['public_pooled_gain_pct_mae_rmse'],
            'public_raw_block_overlap_failure_preserved':True,'frozen_scored_targets_disjoint':True,
            'privateFIT_evaluated':j['private_FIT_evaluated'],'chosen_before1439':j['chosen_before1439'],
            'recipe_closed':not j['eligible_before1439']})
        state['next_work']='38public-only family closed: publicMAE/RMSE gains are component evidence, privateFITfailed. Complete3reviews; prepare39newsequentialinitialization+unchanged34localtraining,not38data/step/lossretry.0accepted/0official.'
        state['gpu_inference_completed']='9finalattention-LoRA fits through38(4in34,4in36,1publicdomain38),13smallheads,7PFNcontextualfits.4unscoredLoRAsmokesincludingoriginal34failedinterface. Allfailures/limitsretained.'
    if (HERE/'batch39/native_job.json').exists():
        state['current_gpu_job']={'batch':39,'registered':read(HERE/'batch39/native_job.json'),
            'terminal':read(HERE/'batch39/TERMINAL.json') if (HERE/'batch39/TERMINAL.json').exists() else 'running'}
        state['next_work']='Finish39sequentialtransfer: fixedpublic38adaptermergedasinit,exact34localrecipe2originfits;publictrainingnotrepeated,allcorefunctionsbyte-identical. FixedFIT/3reviews; no1439unlesseligible.'
    if (HERE/'batch39/selection.json').exists():
        j=read(HERE/'batch39/selection.json');state['completed_batches']['39'].update({'new_local300step_fits':2,
            'minimum_increment_pp':j['minimum_increment_pp'],'chosen_before1439':j['chosen_before1439'],
            'public_training_repeated':False,'recipe_closed':not j['eligible_before1439']})
        state['next_work']='Freeze qualified39choice before1439/fullgates/3reviews; noofficial1%claim.' if j['eligible_before1439'] else '39sequentialdomainrecipe failedFIT; closewithout newpublic/localsteps/loss/seed/corpus tuning. Finish3reviewsandsync. Goalactiveandunmet.'
    if (HERE/'batch40/selection.json').exists():
        j=read(HERE/'batch40/selection.json');state['completed_batches']['40'].update({'preregistered_before39FIT':True,
            'new_training':False,'minimum_increment_pp':j['minimum_increment_pp'],
            '39failure_preserved':True,'chosen_before1439':j['chosen_before1439'],'recipe_closed':not j['eligible_before1439']})
    if (HERE/'batch41/selection.json').exists():
        import math
        j=read(HERE/'batch41/selection.json');state['completed_batches']['41'].update({'new_prefix_state_likelihood_fits':2,
            'optimized_dynamic_parameters_each':2,'additional_plugin_moment_estimates_each':61,
            'dynamic_increment_pp':j['dynamic_increment_over_static_and_old_scalar_pp'],
            'state_transient_half_life_minutes':{o:5*math.log(.5)/math.log(m['phi']) for o,m in j['models'].items()},
            'chosen_before1439':j['chosen_before1439'],'recipe_closed':not j['eligible_before1439']})
        state['gpu_inference_completed']='11finalattention-LoRA fits through39(4in34,4in36,1public38,2sequential39),13smallheads,7PFNcontextualfits.5unscoredLoRAinterfacesmokesincludingoriginal34failedcheck.40and41useCPUonly; no active registeredGPU job after39complete.'
        state['next_work']='Finish41affected3reviewsandsync, preserveall41failed/partialfamilies and0accepted/0official. Goal remainsactiveandunmet. No furtherpubliccorpus/step/seed/state-decay tuning. OptionalqueryforadditionalhistoricalCell30weeks remainspending; noinputassumed. Newcontinuationmustpredeclarematerialnewmechanism, notclaimpublicorFITgainasofficial1%.'
    for batch in (42,43):
        if (HERE/f'batch{batch}/selection.json').exists():
            j=read(HERE/f'batch{batch}/selection.json')
            state['completed_batches'][str(batch)].update({'new_final_attention_LoRA_fits':4 if batch==42 else 2,
                'minimum_increment_pp':j['minimum_increment_pp'],'chosen_before1439':j['chosen_before1439']})
    if (HERE/'batch43/selection.json').exists():
        j=read(HERE/'batch43/selection.json')
        state['completed_batches']['43'].update({'new_decision_head_parameters_each':61520,
            'new_head_and_LoRA_trainables_each':1268432,'actual_learned_points_scored':True,
            'real_head_increment_pp':j['minimum_increment_pp'],'smoke_point_max_abs':.25})
        retained='43 learned5action: matched34 increment +.00745436pp; minFIT .05881375%, below both gates, no1439; component only'
        if retained not in state['retained_components']:state['retained_components'].append(retained)
    if (HERE/'batch44/selection.json').exists():
        j=read(HERE/'batch44/selection.json')
        state['completed_batches']['44'].update({'new_input':'measured weekday Grid273 spatial histories',
            'new_inference_calls':2,'unscored_bitwise_repeat':1,'actual_group_size':305,
            'new_training':False,'minimum_increment_pp':j['spatial_increment_pp'],'chosen_before1439':j['chosen_before1439']})
        state['current_gpu_job']={'batch':44,'registered':read(HERE/'batch44/native_job.json'),
            'terminal':read(HERE/'batch44/TERMINAL.json')}
        state['gpu_inference_completed']='17finalattention-LoRA fits through43:34four,36four,38one,39two,42four,43two.13smallCiscoheads,7PFNfits.8unscored2stepLoRA training fits across7smokeattempts, including42compoundtwofits andoriginal34failedcheck.44twofrozen303seriespaths+onebitwiserepeat. All own GPU processes terminal; none running.'
        state['next_work']='Finalize44affected3reviews and sync through44. No currently qualified new direction or accepted CSV. Apply PLAN.batch_loop.stopping: do not spend more training/official quota on closed families without concrete new information. Optional extra-week Cell30 labels question remains unanswered. Need materially new input/mechanism and prospectively fixed validation before renewed work; do not treat more exposed-window searches as evidence of1%.'
        state['execution_checkpoint']={'goal_unmet':True,'no_background_training_running':True,
            'accepted_upgrade_count':0,'new_qualified_test_csv':None,
            'why_no_official_submission':'No new candidate passed original three-window/source/legacy gates and three-role review; FIT-only small gains insufficient.',
            'main_remaining_evidence_gap':'Only same-week exposed diagnostic windows; no additional same-schema labeled weeks found. Additional history would support new temporal validation, not guarantee improvement.',
            'closed_family_policy':'Preserve all failures; no bank/loss/step/seed/group-size retry solely to reach a score.',
            'goal_status_note':'Active and unmet, not marked complete, paused or blocked; no automatic background job implied.'}
    if (HERE/'batch45/selection.json').exists():
        j=read(HERE/'batch45/selection.json');state['completed_batches']['45'].update({
            'minimum_increment_pp':j['minimum_increment_over_control_and13_pp'],'chosen_before1439':j['chosen_before1439'],
            'new_information_representation':'exact positive OOF forecast-ratio empirical law; paired historical-mask/query-mask decisions',
            'two_new06FIT_solves':True,'new_neural_training':False})
    if (HERE/'batch46/selection.json').exists():
        j=read(HERE/'batch46/selection.json');state['completed_batches']['46'].update({
            'activation_passed':j['activation_passed'],'performance_evaluated':j['performance_evaluated'],
            'leading3_variance_fraction':{o:m['leading3_variance_fraction'] for o,m in j['models'].items()},
            'leading_PC1_phi_raw':{o:m['factor_phi_raw'][0] for o,m in j['models'].items()},
            'new_outer_risk_fit':j['performance_evaluated'],'chosen_before1439':j['chosen_before1439']})
        state['execution_checkpoint'].update({'latest_completed_batch':46,
            'additional_history_not_mathematically_necessary':'Extra labeled weeks improve validation evidence, but are not a proven prerequisite for any possible improvement.45/46continued distinct, preregistered mechanisms without new data.',
            'physical_read_vs_causality':'45/46shared weekday860rows physically include861outertruth. Origin861teacher/diagnostic effective dependencies only336..860; no newSunday.46declared no currenttruthaccess was overbroad if interpreted as physicalread; seeCLARIFICATIONS, no retrospectively purified run.'})
        state['next_work']='Finish affected45/46three-role reviews andsync. Empirical query-mask45failed FIT/controlgate; coupled-factor46failed preregistered persistence/variance prerequisites before any newforecast or outer score. Both closed without threshold/kernel/K/representation retries. Goal active andunmet,0accepted/0official, noGPUjob. Extra-week question optional/unanswered; any continuation needs a materially distinct predictive mechanism or input, not a claim that more data is mathematically the only possible route.'
    for batch in (45,46):
        if str(batch) in state['completed_batches']:
            reviews=list((HERE/f'batch{batch}').glob('review_*.json'))
            verdicts={p.stem:read(p).get('protocol_pass',False) for p in reviews}
            state['completed_batches'][str(batch)].update({'review_protocol_pass_by_role':verdicts,
                'all_three_protocol_pass':len(reviews)==3 and all(verdicts.values())})
    if (HERE/'batch46/review_leakage.json').exists():
        state['completed_batches']['46']['physical_read_promise_deviation_preserved']=True
        state['completed_batches']['46']['effective_prefix_dependency_pass']=True
        state['completed_batches']['46']['not_reclassified_as_protocol_pass']=True
    state['pending_current_reviews']=[{'batch':b,'present':len(list((HERE/f'batch{b:02}').glob('review_*.json')))} for b in range(35,47) if len(list((HERE/f'batch{b:02}').glob('review_*.json')))!=3]
    if (HERE/'batch46/selection.json').exists() and not state['pending_current_reviews']:
        state['next_work']='45/46three-role reviewscomplete; bothclosed, no qualifiedCSV or official submission.46literal physicalread protocol deviation remains unpassed, effectivepastdependency verified. Before further optimization, distinguish untested forecast-error conditional variance from oldvolatility_subsets rawtraffic-shrinkage and41conditionalmean/state models; no ARCH/GARCH equivalent found in scopedCell30script/review search. Any new recipe requires preregistered mechanism evidence and physical per-origin prefix loading, not a scalar/persistence/K/kernel/oldbank retry. Extra-week input remains optional and unanswered. Goalactiveandunmet.'
        state['execution_checkpoint']['unexecuted_next_hypothesis']='Forecast-error conditional variance, distinct from rawtraffic volatility shrinkage; no new variance model or fit yet. Mechanism evidence/precise preregistration needed before any outer risk search.'
    state['goal_completion_evidence']={'sameCSVofficialfive1pct':False,'new_qualified_test_CSV':None,
        'accepted_upgrades':0,'official_submissions':0,'goal_not_marked_complete':True}
    (HERE/'RUN_STATE.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'experiment_rows':len(rows),'distinct_reference_scopes_explicit':True,'accepted_upgrades':0,'official_submissions':0,'SCS_completed':scs.exists()}))

if __name__=='__main__':main()
