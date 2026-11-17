from pathlib import Path
import csv,json,datetime,hashlib
import numpy as np

P=Path(__file__).resolve().parent
payload=json.loads((P/'exports/payload.json').read_text())
result=json.loads((P/'feedback_blend_results.json').read_text())
file=P/'exports'/payload['models'][0]['filename']
with file.open(encoding='utf8',newline='') as f:rows=list(csv.reader(f))
assert len(rows)==290 and all(len(r)==31 for r in rows)
assert rows[0]==payload['columns']
times=[r[0] for r in rows[1:]]
assert times==payload['timestamps'] and len(set(times))==289
stamps=[datetime.datetime.fromisoformat(t) for t in times]
assert all(b-a==datetime.timedelta(minutes=5) for a,b in zip(stamps,stamps[1:]))
actual=np.array([r[1:] for r in rows[1:]],float)
expected=np.load(P/'feedback_blend_predictions.npz')['selected']
assert np.array_equal(actual,expected) and np.isfinite(actual).all() and (actual>=0).all()
old=P.parent/'uniform_official_20261115'
bank=dict(np.load(old/'inputs/scored_forecasts.npz'))
experts=np.load(P/'inputs/four_expert_predictions.npz')
new_scores={r['name']:r['scores'] for r in json.loads((P/'official_feedback.json').read_text())['records']}
scores=json.loads((old/'inputs/official_reference.json').read_text())['scores']|new_scores
for n in new_scores:bank[n]=experts[n+'_1728']
weights=result['selected']['weights']
mixed=sum(w*bank[n] for n,w in weights.items())
assert np.allclose(actual,mixed,rtol=1e-14,atol=1e-8)
assert not np.array_equal(actual,bank['Second'])
for n in new_scores:
    assert np.array_equal(bank[n],np.array(next(m['values'] for m in json.loads((P.parent/'base_model_official_probe_20261117/exports/payload.json').read_text())['models'] if {'Chronos2':'CHRONOS2_LOGJOINT_FT_Q50','T0beta':'T0BETA_LOG_Q50','TimesFM':'TIMESFM_RAW_Q50','T0gamma':'T0GAMMA_RAW_Q50'}[n]==m['id'])))
    assert not np.array_equal(actual,bank[n])
# Independent mixture-MSE identity, using weighted endpoint losses minus dispersion.
w=np.array(list(weights.values()));ps=np.stack([bank[n] for n in weights])
endpoint=np.array([scores[n][1]**2 for n in weights])
rmse=float(np.sqrt(w@endpoint-np.sum(w*np.mean((ps-actual)**2,axis=(1,2)))))
assert abs(rmse-result['selected']['rmse_from_aggregate_identity'])<1e-6
proof={'status':'passed','filename':file.name,'rows':289,'columns':31,'forecast_cells':8670,
       'exact_payload_and_frozen_prediction_match':True,'recomputed_convex_blend_match':True,
       'all_four_experts_match_original_delivered_values':True,'distinct_from_second_and_four_bases':True,
       'nonnegative_finite':True,'timestamps_exact_and_5min':True,
       'identity_rmse_recomputed_alternative_formula':rmse,
       'first_timestamp':times[0],'last_timestamp':times[-1],
       'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),
       'scope':'Export/weight consistency only. Candidate has not been officially scored and has not passed five-metric performance acceptance.'}
(P/'verification.json').write_text(json.dumps(proof,indent=2),encoding='utf8')
print(json.dumps(proof,indent=2))
