"""Resume only missing public source files after a terminated transient DNS failure."""
import json,gzip,hashlib
from pathlib import Path
import numpy as np
import acquire_public as original
HERE=Path(__file__).resolve().parent
first_download=original.download
def download(i):
    p=original.CACHE/f'X{i:02}.gz'
    if not p.exists():return first_download(i)
    # Full decompression verifies gzip CRC; measurements and schema use the original checks.
    with gzip.open(p,'rt') as f:all_columns=np.loadtxt(f)
    assert all_columns.shape==(2016,720)
    real=all_columns[:,::5];assert np.isfinite(real).all() and (real>=0).all()
    physical=real*100;f32=physical.astype(np.float32);assert np.isfinite(f32).all()
    record={'file':p.name,'url':original.BASE+p.name,'sha256':original.sha(p),'bytes':p.stat().st_size,
        'source_shape':list(all_columns.shape),'retained_measured_columns':list(range(0,720,5)),
        'maximum_f32_relative_roundoff':float(np.max(abs(f32.astype(float)-physical)/np.maximum(physical,1))),
        'zero_points':int(np.count_nonzero(real==0)),'existing_complete_gzip_reused_without_download':True}
    print('VERIFIED_EXISTING_PUBLIC_WEEK',p.name,flush=True);return i,f32,record
if __name__=='__main__':
    original.download=download
    try:
        original.main();r=json.loads((HERE/'PUBLIC_DATA_QUALITY.json').read_text())
        original.write(HERE/'SETUP_TERMINAL.json',{'status':'complete','corpus_sha256':r['corpus_sha256'],
            'corpus_path':r['corpus_path'],'new_packages_installed':[],'private_data_accessed':False,
            'resume_after_diagnosed_DNS_failure':True,'original_failure_preserved':'acquisition01_TERMINAL.json'})
    except Exception as e:original.write(HERE/'SETUP_TERMINAL.json',{'status':'failed','error':repr(e),'new_training':False});raise
