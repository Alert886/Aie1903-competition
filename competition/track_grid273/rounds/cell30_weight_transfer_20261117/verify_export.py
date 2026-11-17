from pathlib import Path
import csv,json,datetime,hashlib
import numpy as np

P=Path(__file__).resolve().parent
payload=json.loads((P/'exports/payload.json').read_text())
file=P/'exports'/payload['filename']
with file.open(encoding='utf8',newline='') as f:rows=list(csv.reader(f))
assert len(rows)==290 and all(len(row)==274 for row in rows)
assert rows[0]==payload['rows'][0] and rows[0][0]=='timestamp'
times=[r[0] for r in rows[1:]]
assert times==[r[0] for r in payload['rows'][1:]] and len(set(times))==289
stamps=[datetime.datetime.fromisoformat(t) for t in times]
assert all(b-a==datetime.timedelta(minutes=5) for a,b in zip(stamps,stamps[1:]))
actual=np.array([row[1:] for row in rows[1:]],float)
frozen=np.load(P/'predictions.npz')['prediction_1728']
assert actual.shape==(289,273) and np.array_equal(actual,frozen)
assert np.isfinite(actual).all() and (actual>=0).all()
plan=json.loads((P/'PLAN.json').read_text());w=np.array([x['weight'] for x in plan['components']])
bank=np.load(P/'formal_sources.npz')
ps=np.stack([bank[k] for k in ['balanced_native_1728','multifamily_1728','chronos_uniform_raw_ft_q50_1728']])
assert np.allclose(actual,np.tensordot(w,ps,axes=1),rtol=1e-14,atol=1e-8)
assert not np.array_equal(actual,ps[0]) and not np.array_equal(actual,ps[1])
assert (actual>=ps.min(0)-1e-8).all() and (actual<=ps.max(0)+1e-8).all()
cell=P.parents[2]/'track_cell30/rounds/aggressive_four_feedback_20261117/convex_results.json'
cw=json.loads(cell.read_text())['selected']['weights']
assert np.array_equal(w,[cw['Second'],cw['Clean7'],cw['Chronos2']])
meta=json.loads((P/'frozen_mapping.json').read_text())
assert meta['chronos_prefix_metadata']['1728']['max_training_label']==1727
proof={'status':'passed','filename':file.name,'rows':289,'columns':274,'grid_forecast_cells':78897,
       'weights_exactly_equal_cell30_latest':True,'source_mapping_is_analogy_not_identical_models':True,
       'csv_exactly_matches_frozen_predictions':True,'independent_source_weight_reconstruction_matches':True,
       'timestamps_unique_5min_and_template_exact':True,'nonnegative_finite_within_source_envelope':True,
       'first_timestamp':times[0],'last_timestamp':times[-1],
       'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),
       'performance_acceptance_passed':False,
       'scope':'Fixed-weight transfer export integrity only; no claim of official score improvement or complete original source audit.'}
(P/'verification.json').write_text(json.dumps(proof,indent=2),encoding='utf8')
print(json.dumps(proof,indent=2))
