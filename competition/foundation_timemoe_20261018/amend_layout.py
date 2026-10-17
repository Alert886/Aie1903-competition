"""Pre-inference correctness repair: layout-stable reductions, never tolerance relaxation."""
from pathlib import Path
import json,hashlib,shutil
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    archive=ROOT/'archives/pre_layout_fix';assert not archive.exists();archive.mkdir(parents=True)
    names=['run_timemoe.py','audit_timemoe.py','protocol.json','source_registration.json'];prior={n:sha(ROOT/n) for n in names}
    for n in names:shutil.copy2(ROOT/n,archive/n)
    for name in ['run_timemoe.py','audit_timemoe.py']:
        p=ROOT/name;t=p.read_text(encoding='utf-8');assert 'dtype=np.float64,copy=True)' in t;t=t.replace('dtype=np.float64,copy=True)','dtype=np.float64,copy=True,order=\'C\')');compile(t,str(p),'exec');p.write_text(t,encoding='utf-8')
    amendment=dict(reason='Future-mutation CPUcheck detected F-vs-C memory layout changing float64 std reduction by 5.587935447692871e-9 despite identical history; normalize from explicitly C-contiguous historical array. FP32 normalized input difference was zero.',before_source_sha256=prior,no_model_inference_before=True,no_DEV_scoring_before=True,tolerance_relaxed=False,official_sources_unchanged=True)
    (ROOT/'layout_amendment.json').write_text(json.dumps(amendment,indent=2)+'\n',encoding='utf-8')
    p=ROOT/'protocol.json';v=json.loads(p.read_text());v['normalization_memory_layout']='Explicit C-contiguous float64 historical window before reduction, independent of source dataframe/copy layout';v['pre_inference_layout_amendment_sha256']=sha(ROOT/'layout_amendment.json');p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    # Receipt records immutable downloaded weights; preserve old protocol reference and bind new one.
    p=ROOT/'download_receipt.json';shutil.copy2(p,archive/p.name);v=json.loads(p.read_text());v['original_protocol_sha256']=v['protocol_sha256'];v['protocol_sha256']=sha(ROOT/'protocol.json');p.write_text(json.dumps(v,indent=2)+'\n')
    (ROOT/'source_registration.json').rename(archive/'source_registration_active_removed.json')
    print('LAYOUT_REPAIR_PRE_INFERENCE',sha(ROOT/'protocol.json'))
if __name__=='__main__':main()
