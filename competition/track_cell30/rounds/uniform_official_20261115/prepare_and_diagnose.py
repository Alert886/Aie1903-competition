"""Archive official feedback and diagnose known forecast directions without hidden labels."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

P=Path(__file__).resolve().parent; ROOT=P.parents[2]
OLD=P.parent/'rank1_rel3_guarded_20261114'
KEYS=['MAE','RMSE','MAPE','masked_low','masked_high']

def main():
    P.mkdir(exist_ok=True); inp=P/'inputs';inp.mkdir(exist_ok=True)
    history=json.loads((ROOT/'official_history_20261111/official_submissions.json').read_text())['records']
    additions=[
      ('grid273','2026-11-14 23:51:57','grid273_BALANCED_NATIVE_20261114.csv','7f08c772-1cd3-4cda-83a2-769e5a7fae2b',[127954.6112,553434.9655,509.6206,49.2759,41.4658]),
      ('grid273','2026-11-14 23:51:35','grid273_MASKED100K_SPECIALIST_20261114.csv','49ca0f5c-5677-4475-ae57-5656d3ee4a42',[128104.6475,559820.4895,287.3667,62.7300,37.7343]),
      ('cell30','2026-11-14 20:02:26','cell30_CLEAN7_MULTIFAMILY_GUARDED_20261114.csv','88736f6d-ef1c-488a-8ab7-2df29c2c310a',[419356.2483,864341.9403,33.1743,30.0586,25.5201]),
      ('cell30','2026-11-14 20:03:53','cell30_RANK1_HUNTER_MAPE_300K_20261114.csv','b944d428-6b91-48c1-9508-8cf4dfaefe64',[437522.9537,894007.9603,32.0965,29.3417,27.6050]),
      ('cell30','2026-11-12 10:52:45','cell30_BATCH30_DEPLOYMENT_RESEARCH_20261112.csv','0f26b606-b745-4ef2-946b-eccfa45a10d5',[419994.9524,856876.5884,35.8874,30.8464,25.7120]),
      ('cell30','2026-11-15 00:16:13','cell30_RANK1_HUNTER_MASKED1M_20261114.csv','ec8cfcac-313c-40eb-9aef-68557e3ecb7b',[613391.2089,943166.5360,152.8972,48.3508,23.0055]),
      ('grid273','2026-11-12 11:50:43','grid273_FOUR_CORE_AGGRESSIVE_20261112.csv','c1f8be11-6cc4-486e-acfd-3e101a3659a7',[130194.6385,556668.0633,1626.4745,43.9719,41.3316]),
      ('grid273','2026-11-12 11:36:02','grid273_AGGRESSIVE_CORE_RESEARCH_20261112.csv','e84d8d5c-791c-4373-84a4-6a57a09eb8f5',[131008.4659,556873.1584,177.6269,51.9992,42.1659])
    ]
    extra=[]
    for track,date,file,sid,vals in additions:
        extra.append(dict(track=track,submitted_at=date,file=file,submission_id=sid,evaluator='aie1903-pdf-1',source='Authenticated official /submit page observed 2026-11-15; earlier screenshot receipts cross-checked',**dict(zip(KEYS,vals))))
    (P/'official_feedback.json').write_text(json.dumps({'metric_order':KEYS,'records':extra,'source_url':'http://10.20.30.29:8000/submit','coverage':'Eight recent submissions visible on /submit, not a complete submission census.','remaining_attempts_observed':{'cell30':1,'grid273':2},'batch30_filename_note':'Full basename now confirmed on authenticated page.','correction':'Grid MASKED100K screenshot UUID transcription corrected from 5566 to 5656 using official page.'},ensure_ascii=False,indent=2),encoding='utf8')
    old_grid=ROOT/'track_grid273/rounds/all5_1pct_and_rank1_20261114/exports/pair_results.json'
    estimate=json.loads(old_grid.read_text())['candidates'];baseline=np.array([127890.4981,553327.6034,512.4291,49.413,41.5171]);grid=[]
    for rec in extra[:2]:
        key='BALANCED_NATIVE' if 'BALANCED' in rec['file'] else 'MASKED100K_SPECIALIST'
        actual=np.array([rec[k] for k in KEYS]);est=np.array(estimate[key]['heuristic_official_estimate_not_score'])
        grid.append({'file':rec['file'],'official':actual.tolist(),'prior_heuristic':est.tolist(),'official_gain_gpu1_pct':(100*(1-actual/baseline)).tolist(),'estimate_error_relative_actual_pct':(100*(est/actual-1)).tolist()})
    (P/'grid_transfer_error.json').write_text(json.dumps(grid,indent=2))
    ref=OLD/'refs/second_official';plan=json.loads((ref/'plan.json').read_text());frames={};scores={};schema=None;timestamps=None
    def checked_frame(path):
        nonlocal schema,timestamps
        frame=pd.read_csv(path)
        assert frame.shape==(289,31) and not frame.iloc[:,0].duplicated().any()
        if schema is None:schema=list(frame.columns);timestamps=frame.iloc[:,0].astype(str).tolist()
        assert list(frame.columns)==schema and frame.iloc[:,0].astype(str).tolist()==timestamps
        a=frame.iloc[:,1:].to_numpy(float);assert np.isfinite(a).all()
        return a
    for r in plan['inputs']:
        f=ref/'inputs'/r['filename'];frames[r['name']]=checked_frame(f);scores[r['name']]=np.array(r['metrics'])
    second=next(r for r in history if r['file']=='CELL30_20261108_SECOND_GUARDED.csv')
    frames['Second']=checked_frame(ref/'CELL30_20261108_SECOND_GUARDED.csv');scores['Second']=np.array([second[k] for k in KEYS])
    for name,fn,rec in [('Clean7',OLD/'cell30_CLEAN7_MULTIFAMILY_GUARDED_20261114.csv',extra[2]),('RelativeHunter',OLD/'board_hunters/cell30_RANK1_HUNTER_MAPE_300K_20261114.csv',extra[3]),('Mask1mHunter',OLD/'board_hunters/cell30_RANK1_HUNTER_MASKED1M_20261114.csv',extra[5])]:
        frames[name]=checked_frame(fn);scores[name]=np.array([rec[k] for k in KEYS])
    np.savez_compressed(inp/'scored_forecasts.npz',**frames)
    (inp/'official_reference.json').write_text(json.dumps({'metric_order':KEYS,'scores':{k:v.tolist() for k,v in scores.items()},'second_inputs':plan['inputs'],'second_weights':plan['weights'],'columns':schema,'timestamps':timestamps,'use':'Known submitted forecasts and published scores for diagnostic replay only; contains no hidden target labels.'},indent=2))
    diagnosis=[]
    for a,b in [('Second','Clean7'),('Clean7','RelativeHunter'),('Second','R65_weekend'),('Substantial','R65_weekend'),('Substantial','Clean7'),('Clean7','Mask1mHunter')]:
        A,B=frames[a],frames[b];ma,mb=scores[a][1]**2,scores[b][1]**2;d=float(np.mean((B-A)**2))
        # MSE((1-w)A+wB)=MSE(A)+w*(MSE(B)-MSE(A)-D)+w^2*D.
        derivative=mb-ma-d
        diagnosis.append({'from':a,'toward':b,'prediction_rms_distance':float(np.sqrt(d)),
            'initial_mse_directional_derivative':float(derivative),
            'rmse_for_fixed_fraction':{str(w):float(np.sqrt((1-w)*ma+w*mb-w*(1-w)*d)) for w in [.1,.25,.5]},
            'all5_official_gain_endpoint_pct':(100*(1-scores[b]/scores[a])).tolist(),
            'interpretation':'positive derivative: infinitesimal convex blend worsens exact official MSE; negative: initially improves. Other losses not identified by RMSE.'})
    weights=np.array(plan['weights']);base=np.stack([frames[r['name']] for r in plan['inputs']]);rmses=np.array([r['metrics'][1] for r in plan['inputs']])
    reconstructed=np.einsum('i,ith->th',weights,base);np.testing.assert_allclose(reconstructed,frames['Second'],rtol=1e-12,atol=1e-5)
    assert abs(weights.sum()-1)<1e-12
    predicted_mse=float(weights@(rmses**2)-sum(weights[i]*np.mean((base[i]-reconstructed)**2) for i in range(len(weights))))
    reconstruction={'prediction_max_abs_error':float(np.max(abs(reconstructed-frames['Second']))),'identity_rmse':float(np.sqrt(predicted_mse)),'official_rmse':float(scores['Second'][1]),'headers_timestamps_verified':True}
    assert abs(reconstruction['identity_rmse']-reconstruction['official_rmse'])<.001
    (P/'official_geometry.json').write_text(json.dumps({'pairs':diagnosis,'second_guarded_reconstruction':reconstruction,'score_rounding':4,'same_target_assumption':True,'use':'diagnosis only, no hidden labels reconstructed or score-trained candidate'},indent=2))
    refp=OLD/'refs/pct_specialist';a=np.load(refp/'origins/1728/latest.npy');np.testing.assert_allclose(a,frames['Substantial'],rtol=1e-14,atol=1e-7)
    # Avoid parsing Sunday values: pandas skips those rows before reading labels.
    df=pd.read_csv(refp/'cell_30_train.csv',skiprows=range(1,291))
    assert df.shape==(1438,31) and str(df.iloc[0,0]).startswith('2024-12-02')
    df.to_csv(inp/'weekday.csv',index=False)
    arrays={}
    for o in [336,625,861,1150,1439,1728]:
        for k in ['latest','learned','quantiles']:arrays[f'{k}_{o}']=np.load(refp/f'origins/{o}/{k}.npy')
    arrays['levels']=np.array([.01,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.99])
    np.savez_compressed(inp/'parent_native.npz',**arrays)
    print('exact Substantial parent verified; weekday inputs prepared')
    for row in diagnosis:print(row['from'],row['toward'],'dMSE',round(row['initial_mse_directional_derivative']), 'RMSE at .25',row['rmse_for_fixed_fraction']['0.25'])
    for row in grid:print(row['file'],'official gains',row['official_gain_gpu1_pct'])

if __name__=='__main__':main()
