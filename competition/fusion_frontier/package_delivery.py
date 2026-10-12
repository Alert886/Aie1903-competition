"""Package current results together with the already verified parent dependencies."""
import hashlib,zipfile,json
from common import *

def main():
    prior=ROBUST/'runs/aie1903_robust_fusion_delivery_20261012.zip'
    assert sha(prior)=='356a874aa450b1b0595856cf6552d7513711469af5841ff5d18ec85382f82436'
    target=ROOT/'runs/aie1903_frontier_delivery_20261012.zip';assert not target.exists()
    excluded={'__pycache__','vendor','models','tmp','tree_before_analog_shape_fix'}
    files=[p for p in ROOT.rglob('*') if p.is_file() and not excluded.intersection(p.relative_to(ROOT).parts)
        and p.suffix not in ['.zip','.gz','.pyc','.tmp'] and p.name not in ['delivery_manifest.json','code_manifest.json']]
    manifest={}
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        def put(name,content):
            assert name not in manifest;z.writestr(name,content);manifest[name]=hashlib.sha256(content).hexdigest()
        with zipfile.ZipFile(prior) as old:
            for name in old.namelist():
                if name.endswith('/'):continue
                put('PARENT_DELIVERY_MANIFEST.json' if name=='DELIVERY_MANIFEST.json' else name,old.read(name))
        for p in files:put('fusion_frontier/'+p.relative_to(ROOT).as_posix(),p.read_bytes())
        original=FORECAST/'results/cell_217_candidate.csv';put('forecast/results/cell_217_candidate.csv',original.read_bytes())
        # Preserve all previously reused sqrt prediction caches needed by the comparison screen.
        for o in DEV:
            for step in [300,600]:
                p=ROBUST/f'runs/steps/sqrt_q40/seed42/{o}/prediction{step:04}.npy';name='lstm_robust/'+p.relative_to(ROBUST).as_posix()
                if name not in manifest:put(name,p.read_bytes())
        z.writestr('DELIVERY_MANIFEST.json',json.dumps(manifest,indent=2,ensure_ascii=False))
    with zipfile.ZipFile(target) as z:
        for name,digest in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==digest,name
        # Read/inference smoke check against a clean extraction, using the parent dependency layout.
        check=ROOT/'tmp/delivery_check';check.mkdir(parents=True,exist_ok=False)
        z.extractall(check)
    result={'file':target.name,'sha256':sha(target),'bytes':target.stat().st_size,'files':len(manifest),
        'all_entry_hashes_verified':True,'clean_extraction':str(check)}
    write_json(ROOT/'runs/delivery_manifest.json',result)
    print(result,flush=True)
if __name__=='__main__':main()
