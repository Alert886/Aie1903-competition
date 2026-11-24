"""Verify every CSV against unmodified native quantiles and shared official template."""
from pathlib import Path
import csv,json,hashlib,datetime,zipfile
import numpy as np

P=Path(__file__).resolve().parent
manifest=json.loads((P/'manifest.json').read_text(encoding='utf8'))
records=[]
for row in manifest['models']:
    sid=row['id'];q=np.load(P/'inputs'/f'{sid}_native_quantiles.npy',allow_pickle=False)
    levels=np.array(row['levels']);idx=np.flatnonzero(np.isclose(levels,.5,rtol=0,atol=1e-12))
    assert len(idx)==1 and int(idx[0])==row['selected_index']
    expected=q[int(idx[0])].astype(float)
    meta=row['source_metadata']
    if 'seed_provenance' in meta:
        assert len(meta['seed_provenance'])==2
        for source in meta['seed_provenance']:
            assert source['origin']==1728 and source['max_training_label']==1727 and source['method']=='log_joint'
    else:assert meta['origin']==1728 and meta['max_observation']==1727
    file=P/'exports'/row['filename']
    with file.open(encoding='utf8',newline='') as f:got=list(csv.reader(f))
    assert len(got)==290 and all(len(r)==31 for r in got)
    assert got[0]==manifest['columns']
    times=[r[0] for r in got[1:]];assert times==manifest['timestamps'] and len(set(times))==289
    stamps=[datetime.datetime.fromisoformat(t) for t in times]
    assert all(b-a==datetime.timedelta(minutes=5) for a,b in zip(stamps,stamps[1:]))
    arr=np.array([r[1:] for r in got[1:]],float)
    assert np.array_equal(arr,expected) and np.isfinite(arr).all() and (arr>=0).all()
    records.append({'id':sid,'filename':row['filename'],'rows':289,'columns':31,'native_q50_exact_match':True,
                    'metadata_cutoff_original':1727,'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'bytes':file.stat().st_size})
assert len(set(r['sha256'] for r in records))==len(records)==6
result={'status':'passed','models':records,'template_first':times[0],'template_last':times[-1],
        'scope':'Export and stored provenance validation. No new training, label reads or complete re-audit of original training pipeline. Model family rankings and official performance remain unknown.'}
(P/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf8')
with zipfile.ZipFile(P/'exports/cell30_SIX_BASE_MODELS_Q50_20261117.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for r in records:z.write(P/'exports'/r['filename'],r['filename'])
    z.write(P/'README.md','README.md')
print(json.dumps(result,indent=2))
