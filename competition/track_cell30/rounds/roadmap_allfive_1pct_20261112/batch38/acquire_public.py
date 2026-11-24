"""Profile original-owner public data; raw corpus stays in the temp cache."""
import sys,json,urllib.request,gzip,hashlib,tempfile,concurrent.futures
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
CACHE=Path(tempfile.gettempdir())/'aie1903-abilene-domain-20261112'
BASE='https://www.cs.utexas.edu/~yzhang/research/AbileneTM/'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def download(i):
    p=CACHE/f'X{i:02}.gz'
    if p.exists():raise FileExistsError(p)
    url=BASE+p.name
    with urllib.request.urlopen(url,timeout=30) as f:body=f.read()
    p.write_bytes(body)
    with gzip.open(p,'rt') as f:all_columns=np.loadtxt(f)
    assert all_columns.shape==(2016,720),all_columns.shape
    real=all_columns[:,::5];assert np.isfinite(real).all() and (real>=0).all()
    physical=real*100;f32=physical.astype(np.float32)
    assert np.isfinite(f32).all()
    record={'file':p.name,'url':url,'sha256':sha(p),'bytes':len(body),'source_shape':list(all_columns.shape),
        'retained_measured_columns':list(range(0,720,5)),'maximum_f32_relative_roundoff':float(np.max(abs(f32.astype(float)-physical)/np.maximum(physical,1))),
        'zero_points':int(np.count_nonzero(real==0))}
    print('PUBLIC_WEEK_PROFILED',p.name,len(body),flush=True)
    return i,f32,record
def main():
    dest=HERE/'PUBLIC_DATA_QUALITY.json'
    if dest.exists():raise FileExistsError(dest)
    CACHE.mkdir(exist_ok=True)
    with urllib.request.urlopen(BASE+'readme.txt',timeout=20) as f:readme=f.read()
    (HERE/'public_source_readme.txt').write_bytes(readme)
    lines=readme.decode().splitlines();dates={}
    for line in lines:
        fields=line.split()
        if len(fields)==2 and fields[1].startswith('X'):
            try:dates[int(fields[1][1:])]=np.datetime64(fields[0],'D')
            except ValueError:pass
    assert all(dates[i+1]-dates[i]==np.timedelta64(7,'D') for i in range(6,20))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:rows=sorted(pool.map(download,range(6,21)))
    series=np.concatenate([r[1] for r in rows]);ntrain=12*2016;train=series[:ntrain];val=series[ntrain:]
    assert train.shape==(24192,144) and val.shape==(6048,144)
    assert dates[6]==np.datetime64('2004-05-01') and dates[18]==np.datetime64('2004-07-24')
    out=CACHE/'public_dataset.npz';assert not out.exists()
    origins=np.array([ntrain+w*2016+d for w in range(3) for d in (576,1440)],int)
    assert (origins>=ntrain).all() and (origins+289<=len(series)).all()
    np.savez_compressed(out,series=series,training_end=ntrain,validation_origins=origins)
    def profile(x):return {'shape':list(x.shape),'nonfinite':int(np.count_nonzero(~np.isfinite(x))),
        'negative':int(np.count_nonzero(x<0)),'zero_points':int(np.count_nonzero(x==0)),
        'all_zero_rows':int(np.count_nonzero(np.all(x==0,axis=1))),
        'constant_columns':int(np.count_nonzero(np.ptp(x,axis=0)==0)),
        'duplicate_value_rows':int(len(x)-len(np.unique(x,axis=0))),
        'physical_value_quantiles':np.quantile(x,[0,.01,.5,.99,1]).tolist()}
    write(dest,{'status':'profiled_before_training','original_owner':BASE,'source_readme_sha256':sha(HERE/'public_source_readme.txt'),
        'source_files':{str(i):r for i,_,r in rows},'corpus_path':str(out),'corpus_sha256':sha(out),
        'grain':'one5minute measured144ODtrafficmatrix','unit':'bytesper5min,sourcecounts multiplied100',
        'training':profile(train),'finetune_heldout':profile(val),'validation_origins':origins.tolist(),
        'train_start_provider_date':str(dates[6]),'heldout_start_provider_date':str(dates[18]),
        'provider_selected_week_start_continuity_days':7,'timezone_and_exact_midnight_not_documented':True,
        'calendar_covariates_or_crossdataset_time_joins':False,'nontraffic_estimate_columns_excluded':True,
        'raw_zeros_retained_not_imputed_missing':True,'raw_and_corpus_not_for_Git_upload':True,
        'competition_sunday_or_hidden_labels_accessed':False,'private_labels_used':False,
        'checks_interpretation':'No malformed/nonfinite/negative matrix accepted. Value duplicates/zeros do notduplicate timeIDs; originalweekorder givesunique rowindex. No known missing-value sentinel is supplied; zeros remain recordedmeasurements,notassumedmissing. Domain/clockalignmentnotclaimed.'})
    print('PUBLIC_CORPUS_READY',out,sha(out),flush=True)
if __name__=='__main__':
    try:
        main();receipt=json.loads((HERE/'PUBLIC_DATA_QUALITY.json').read_text())
        write(HERE/'SETUP_TERMINAL.json',{'status':'complete','corpus_sha256':receipt['corpus_sha256'],
            'corpus_path':receipt['corpus_path'],'new_packages_installed':[],'private_data_accessed':False})
    except Exception as e:
        write(HERE/'SETUP_TERMINAL.json',{'status':'failed','error':repr(e),'new_training':False});raise
