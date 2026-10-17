"""Repair only the new runtime; omit unused joblib pickle test fixtures."""
from pathlib import Path
import subprocess,urllib.request,json,hashlib,zipfile,io
ROOT=Path(__file__).resolve().parent;P=ROOT.parent;ENV=P/'.venv-tabicl'
def main():
    uv=P/'innovation_20261018/bootstrap/bin/uv';target=next((ENV/'lib').glob('python*/site-packages'))
    meta=json.load(urllib.request.urlopen('https://pypi.org/pypi/joblib/1.5.3/json',timeout=30));item=next(e for e in meta['urls'] if e['filename'].endswith('.whl'))
    raw=urllib.request.urlopen(item['url'],timeout=30).read();assert hashlib.sha256(raw).hexdigest()==item['digests']['sha256'];skipped=[];installed=[]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name in z.namelist():
            if name.endswith('/'):continue
            if '/test/' in name or '/tests/' in name:skipped.append(name);continue
            dest=(target/name).resolve();assert dest.is_relative_to(target.resolve());dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read(name));installed.append(name)
    versions=['scikit-learn==1.8.0','statsmodels==0.14.6','einops==0.8.2','threadpoolctl==3.6.0','patsy==1.0.2','lightgbm==4.7.0','psutil==7.2.2']
    subprocess.run([str(uv),'pip','install','--python',str(ENV/'bin/python'),'--no-deps','--link-mode=copy',str(ROOT/'research/tabicl-2.2.0-py3-none-any.whl'),*versions],check=True)
    (ROOT/'environment_install_repair.json').write_text(json.dumps(dict(reason='uv rename of unused joblib/test/data historical pickle fixture returned Permission denied; runtime files installed from hash-verified official wheel.',joblib_wheel=item['filename'],sha256=item['digests']['sha256'],skipped_unused_test_resources=skipped,installed_file_count=len(installed),old_environment_modified=False,versions=versions),indent=2)+'\n')
    print('ENVIRONMENT_REPAIR_READY',flush=True)
if __name__=='__main__':main()
