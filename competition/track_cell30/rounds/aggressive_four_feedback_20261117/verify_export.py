from pathlib import Path
import csv,json,datetime,hashlib
import numpy as np

P=Path(__file__).resolve().parent;OLD=P.parent/'uniform_official_20261115';PREV=P.parent/'official_four_model_reweight_20261117'
payload=json.loads((P/'exports/payload.json').read_text())
report=json.loads((P/'convex_results.json').read_text())
file=P/'exports'/payload['models'][0]['filename']
with file.open(encoding='utf8',newline='') as f:rows=list(csv.reader(f))
assert len(rows)==290 and all(len(r)==31 for r in rows)
assert rows[0]==payload['columns'] and rows[0][0]=='timestamp'
times=[r[0] for r in rows[1:]]
assert times==payload['timestamps'] and len(set(times))==289
stamps=[datetime.datetime.fromisoformat(t) for t in times]
assert all(b-a==datetime.timedelta(minutes=5) for a,b in zip(stamps,stamps[1:]))
actual=np.array([r[1:] for r in rows[1:]],float)
expected=np.load(P/'convex_predictions.npz')['selected']
assert np.array_equal(actual,expected) and np.isfinite(actual).all() and (actual>=0).all()
bank=dict(np.load(OLD/'inputs/scored_forecasts.npz'))
experts=np.load(PREV/'inputs/four_expert_predictions.npz')
feedback=json.loads((PREV/'official_feedback.json').read_text())['records']
scores=json.loads((OLD/'inputs/official_reference.json').read_text())['scores']
original=np.load(P.parent/'base_model_official_probe_20261117/inputs/formal_predictions.npz')
for row in feedback:
    n=row['name'];bank[n]=experts[n+'_1728'];scores[n]=row['scores']
    assert np.array_equal(bank[n],original[row['export_id']])
weights=report['selected']['weights'];w=np.array(list(weights.values()))
assert w.min()>=0 and abs(w.sum()-1)<1e-12
assert abs(w[4:].sum()-.12413743870841354)<1e-8
ps=np.stack([bank[n] for n in weights])
rebuilt=sum(c*bank[n] for n,c in weights.items())
assert np.allclose(actual,rebuilt,rtol=1e-14,atol=1e-8)
assert (actual>=ps.min(0)-1e-8).all() and (actual<=ps.max(0)+1e-8).all()
old=np.load(PREV/'feedback_blend_predictions.npz')['selected']
assert not np.array_equal(actual,old) and not np.array_equal(actual,bank['Second'])
endpoint=np.array([scores[n][1]**2 for n in weights])
rmse=float(np.sqrt(w@endpoint-np.sum(w*np.mean((ps-actual)**2,axis=(1,2)))))
assert abs(rmse-report['selected']['official_rmse_from_identity_not_new_score'])<1e-6
ix=[0,2,3,4];bound=w@np.array([scores[n] for n in weights])[:,ix]
assert np.allclose(bound,list(report['selected']['four_loss_upper_bounds'].values()))
assert (bound<=np.array(scores['Second'])[ix]*1.02+1e-6).all()
provenance=json.loads((PREV/'inputs/provenance.json').read_text())
for n,origins in provenance.items():
    for o,meta in origins.items():
        cutoff=meta.get('maximum_training_label',meta.get('maximum_observation'))
        assert cutoff<int(o), (n,o,meta)
proof={'status':'passed','filename':file.name,'rows':289,'columns':31,'forecast_cells':8670,
       'exact_payload_and_prediction_match':True,'recomputed_global_convex_weights_match':True,
       'all_four_base_inputs_match_original_exports':True,'all_expert_cutoffs_strictly_before_origins':True,
       'distinct_from_previous_csv_and_second':True,'nonnegative_finite_and_within_source_envelope':True,
       'timestamps_exact_unique_and_5min':True,'alternative_identity_rmse_recomputed':rmse,
       'all_four_weighted_endpoint_bounds_pass_2pct_budget':True,
       'first_timestamp':times[0],'last_timestamp':times[-1],
       'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),
       'scope':'File, algebra and stored cutoff checks. No independent five-loss performance acceptance or full original pipeline audit.',
       'performance_status':'Research candidate, not yet officially scored. Four exact mixed L1-family losses unknown.'}
(P/'verification.json').write_text(json.dumps(proof,indent=2),encoding='utf8')
print(json.dumps(proof,indent=2))
