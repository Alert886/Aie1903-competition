"""One-time, recorded evaluator-only amendment before any GPU/DEV results.

The augmentation code and every prepared tensor byte must remain unchanged.
"""
import json,time
import mixup as m
a=m.a
old=a.read_json(m.ROOT/'runs/tolerance_amendment.json')['old_sources']
new=m.stamp()
assert new['lstm_mixup_20261018/mixup.py']==old['lstm_mixup_20261018/mixup.py']
for key in old:
    if key not in ['lstm_mixup_20261018/evaluate.py','lstm_mixup_20261018/protocol.json']:
        assert old[key]==new[key],key
old_protocol=a.read_json(m.ROOT/'records/pre_tolerance_fix/protocol.json')
new_protocol=a.read_json(m.ROOT/'protocol.json')
for key in set(old_protocol)|set(new_protocol):
    if key not in ['selection','numerical_ratio_tolerance']:
        assert old_protocol.get(key)==new_protocol.get(key),key
assert not (m.ROOT/'runs/models').exists() and not (m.ROOT/'runs/all_dev_results.json').exists()
paths=sorted((m.ROOT/'runs/banks').glob('*/*/*/complete.json'))
assert len(paths)==12
records=[]
for path in paths:
    meta=a.read_json(path);assert meta['identity']['sources']==old
    for name,h in meta['hashes'].items():assert a.sha(path.parent/name)==h
    prior=path.with_name('complete_pre_tolerance_fix.json');assert not prior.exists()
    prior.write_bytes(path.read_bytes())
    meta['identity']['sources']=new
    meta['maintenance']={'reason':'Evaluator-only1e-8 tolerance amendment, before all training/scoring',
                         'prior_manifest_sha256':a.sha(prior),'all_tensor_hashes_unchanged':True}
    a.write_json(path,meta)
    records.append({'path':str(path.relative_to(m.ROOT)),'old_manifest_sha256':a.sha(prior),
                    'new_manifest_sha256':a.sha(path),'tensor_count':len(meta['hashes'])})
a.write_json(m.ROOT/'runs/cache_metadata_amendment.json',{'epoch':time.time(),'script_sha256':a.sha(__file__),
    'records':records,'all_tensors_unchanged':True,'before_training_and_scoring':True})
print(json.dumps({'amended_bank_manifests':len(records),'verified_unchanged_tensors':sum(x['tensor_count'] for x in records)}))
