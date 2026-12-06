"""Verify exported forecast; keep official receipts/estimates outside CSV."""
from pathlib import Path
import hashlib,json,shutil
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
filename='grid273_GPU_GUARDED_BOUNDED_RESEARCH_20261112.csv'
path=HERE/filename
frame=pd.read_csv(path,float_precision='round_trip')
template=pd.read_csv(HERE.parent/'weighted_r70_20261109/inputs/input/data/grid_test.csv')
assert frame.shape==(289,274) and frame.columns.equals(template.columns)
assert frame.iloc[:,0].equals(template.iloc[:,0])
assert frame.iloc[:,0].is_unique
pred=frame.iloc[:,1:].to_numpy(float)
assert np.isfinite(pred).all() and (pred>=0).all()
with np.load(HERE/'trial02/frozen_predictions.npz') as z:
    assert np.array_equal(z['1728_candidate'],pred)
sha=hashlib.sha256(path.read_bytes()).hexdigest()
assert len(path.read_bytes()) < 10*1024*1024
friendly=ROOT/filename
shutil.copyfile(path,friendly)
assert hashlib.sha256(friendly.read_bytes()).hexdigest()==sha

report=json.loads((HERE/'trial02/validation.json').read_text(encoding='utf-8'))
names=['MAE','RMSE','MAPE','MAPE_ge_10000','MAPE_ge_100000']
gpu=np.array([127890.4981,553327.6034,512.4291,49.4130,41.5171])
records=np.array([127380.5978,553327.6034,85.7258,47.5835,40.5929])
gain=np.array([report['pooled']['gain_pct'][m] for m in names])
estimate=gpu*(1-gain/100)
per_window=np.array([[report['windows'][str(o)]['gain_pct'][m] for m in names] for o in (861,1150,1439)])
anchors=gpu[None,:]*(1-per_window/100)
comparison={m:{'official_team_record':float(records[i]),'GPU1_official_anchor':float(gpu[i]),
               'rough_estimate':float(estimate[i]),'estimated_improvement_vs_record_pct':float(100*(1-estimate[i]/records[i])),
               'historical_window_transfer_range':[float(anchors[:,i].min()),float(anchors[:,i].max())]}
            for i,m in enumerate(names)}
receipt={'track':'cell30','filename':'cell30_BATCH30_DEPLOYMENT_RESEARCH_20261112.csv',
 'submission_id':'0f26b606-b745-4ef2-946b-eccfa45a10d5','scored_at':'2026-11-12 10:52:45 Asia/Shanghai',
 'scorer':'aie1903-pdf-1','source':'User screenshot and authenticated official /submissions page verified read-only 2026-11-12',
 'csv_sha256':'6a2d70ecb0cdbcbba4b6939e6f092cd3be107c127015854d6c0a584c27bbbdb2',
 'metrics':{'MAE':419994.9524,'RMSE':856876.5884,'MAPE':35.8874,'MAPE_ge_300000':30.8464,'MAPE_ge_1000000':25.7120},
 'previous_best':[419470.4158,853683.0441,33.3211,29.9891,25.4952],
 'previous_pooled_transfer_estimate':[418640.72055,855290.236096,35.83556008,30.76225675,25.56972624],
 'interpretation':'No new team record. Tiny historical pooled gains did not transfer one-for-one. Do not treat weekday-window estimates as official scores.',
 'submitted_by':'user; agent made no submission'}
(HERE/'cell30_official_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
output={'selected':'trial02','csv':filename,'csv_sha256':sha,'status':'research_export_not_all_five_qualified',
 'selection_reason':'Trial01 discarded for losing to GPU1 MAE/RMSE on all three windows. Trial02 preserves both absolute metrics in fitting windows and improves them in reused1439; keep tiny, bounded correction. Mask1e4 audit regression remains disclosed.',
 'official_reference_verified_at':'2026-11-12 /submissions read-only; 16 Grid273 scored submissions',
 'record_sources':dict(zip(names,['R70 Seven Family','R70 GPU Guarded','MAPE_ONLY_LSTM_GEO_3SEEDS','R75 Bayes Consensus Balanced','R75 Bayes Consensus Balanced'])),
 'estimate_method':'GPU1 official score multiplied by new/GPU1 pooled weekday metric ratio; retrospective descriptive transfer estimate only. Window range is sensitivity, not a confidence interval.',
 'comparison':comparison,'five_record_improvements_proven':False,'automatic_submissions':0,
 'sunday_labels_read_this_run':False,'legacy_exposure':True}
(HERE/'DELIVERY.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
print(json.dumps(output,indent=2))
