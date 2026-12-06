"""Whitelisted source/experiment bundle; unrelated .!!! files remain untouched."""
import hashlib,json,zipfile
from pathlib import Path
from innovation import ROOT,sha,source_hash,read_json,write_json

ALLOWED={'.py','.json','.csv','.npy','.npz','.ipynb','.md','.log','.txt'}

def main():
    ignored={'delivery_manifest.json','package_verification.json'}
    files=sorted(p for p in ROOT.rglob('*') if p.is_file() and p.suffix in ALLOWED
       and p.name not in ignored and not any(part.startswith('.!!!') or part=='__pycache__' for part in p.relative_to(ROOT).parts))
    manifest=dict(source_hash=source_hash(),data=read_json(ROOT/'runs/registration.json')['data'],
       all_history_exposed=True,gpu_seconds=0,selected_candidates=['candidate0','candidate1'],
       status='Research failure; do not replace existing pure or hybrid model',
       files=[dict(path=str(p.relative_to(ROOT)).replace('\\','/'),bytes=p.stat().st_size,sha256=sha(p)) for p in files])
    write_json(ROOT/'delivery_manifest.json',manifest)
    archive=ROOT.parent/(ROOT.name+'_delivery.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files+[ROOT/'delivery_manifest.json']:z.write(p,ROOT.name+'/'+str(p.relative_to(ROOT)).replace('\\','/'))
    with zipfile.ZipFile(archive) as z:
        for row in manifest['files']:
            payload=z.read(ROOT.name+'/'+row['path']);assert len(payload)==row['bytes'] and hashlib.sha256(payload).hexdigest()==row['sha256']
        assert len(z.namelist())==len(files)+1
    verification=dict(verified_files=len(files),manifest_sha256=sha(ROOT/'delivery_manifest.json'),
                      archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,archive_name=archive.name)
    write_json(ROOT/'package_verification.json',verification);print(json.dumps(verification))

if __name__=='__main__':main()
