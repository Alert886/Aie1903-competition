"""Fill missing standard HTTP/regex dependencies in only .venv-sundial before inference."""
from pathlib import Path
import argparse,urllib.request,json,time,sys,subprocess
import download_public as d
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
def download():
    assert not (ROOT/'dependency_supplement.json').exists();wheels=[]
    for package in ['requests','urllib3','charset-normalizer','certifi','regex']:
        with urllib.request.urlopen(f'https://pypi.org/pypi/{package}/json',timeout=60) as r:m=json.load(r)
        d.write(ROOT/'metadata'/f"{package}-{m['info']['version']}-pypi.json",m)
        candidates=[f for f in m['urls'] if f['filename'].endswith('py3-none-any.whl')]
        if not candidates:candidates=[f for f in m['urls'] if 'cp312-cp312-manylinux' in f['filename'] and f['filename'].endswith('x86_64.whl')]
        assert candidates,package;f=sorted(candidates,key=lambda x:x['filename'])[0]
        d.download(f['url'],ROOT/'wheels'/f['filename'],f['size'],f['digests']['sha256'])
        wheels.append(dict(package=package,version=m['info']['version'],filename=f['filename'],sha256=f['digests']['sha256'],bytes=f['size'],requires_dist=m['info']['requires_dist']))
    d.write(ROOT/'dependency_supplement.json',dict(created_unix=time.time(),reason='Inherited modern hub environment lacks requests/urllib3/charset-normalizer/certifi and regex required by fixed old transformers/hub. Add only missing support packages to isolated environment before first smoke/score.',protocol_sha256=d.sha(ROOT/'protocol.json'),source_registration_sha256=d.sha(ROOT/'source_registration.json'),wheels=wheels,model_code_and_experiment_unchanged=True))
def install():
    assert sys.platform=='linux';m=json.loads((ROOT/'dependency_supplement.json').read_text());paths=[]
    for w in m['wheels']:
        p=ROOT/'wheels'/w['filename'];assert p.stat().st_size==w['bytes'] and d.sha(p)==w['sha256'];paths.append(str(p))
    subprocess.run([str(PROJECT/'innovation_20261018/bootstrap/bin/uv'),'pip','install','--python',str(PROJECT/'.venv-sundial/bin/python'),'--no-deps',*paths],check=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['download','install']);a=ap.parse_args();globals()[a.mode]()
