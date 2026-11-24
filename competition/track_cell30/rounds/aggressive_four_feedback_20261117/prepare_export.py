from pathlib import Path
import json,platform
import numpy as np
import scipy

P=Path(__file__).resolve().parent
base=P.parent/'base_model_official_probe_20261117'
manifest=json.loads((base/'manifest.json').read_text(encoding='utf8'))
result=json.loads((P/'convex_results.json').read_text(encoding='utf8'))
selected=np.load(P/'convex_predictions.npz')['selected']
assert selected.shape==(289,30) and np.isfinite(selected).all() and (selected>=0).all()
export=P/'exports';export.mkdir(exist_ok=True)
payload={'columns':manifest['columns'],'timestamps':manifest['timestamps'],
         'models':[{'id':'AGGRESSIVE_REWEIGHT_BALANCED','filename':'cell30_AGGRESSIVE_REWEIGHT_BALANCED_1728_20261117.csv','values':selected.tolist()}]}
(export/'payload.json').write_text(json.dumps(payload,separators=(',',':')),encoding='utf8')
protocol={'seed':None,'randomization':'None: deterministic SLSQP with fixed initial weights',
          'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,
          'selected_id':result['selected']['id'],'weights':result['selected']['weights'],
          'forecast_origin':1728,'maximum_added_expert_training_label':1727,
          'affine_fit_origins':[861,1150],'affine_final_evaluation_window':1439,
          'affine_rejected_for_masked_loss_transfer_failure':True,
          'final_convex_fit_reads_no_labels':True,'official_feedback_fitted':True,'independent_blind_validation':False,
          'feature_rule':'One global convex weight vector. No per-cell, per-time target-conditioned gate and no future target feature.',
          'original_second_clean7_training_fully_reaudited':False}
(P/'export_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf8')
print(json.dumps({'filename':payload['models'][0]['filename'],'shape':selected.shape,'first_timestamp':manifest['timestamps'][0],'last_timestamp':manifest['timestamps'][-1]}))
