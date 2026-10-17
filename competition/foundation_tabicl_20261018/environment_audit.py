"""Read installed official code and dependency versions without CUDA work."""
from pathlib import Path
import sys,importlib.metadata as m,hashlib,json,zipfile
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
def main():
    p=json.loads((ROOT/'protocol.json').read_text());wheel=ROOT/'research'/p['code']['wheel'];assert hashlib.sha256(wheel.read_bytes()).hexdigest()==p['code']['wheel_sha256']
    import tabicl,torch
    base=Path(tabicl.__file__).resolve().parent.parent;records=[]
    with zipfile.ZipFile(wheel) as z:
        for name in z.namelist():
            if not(name.startswith('tabicl/') and name.endswith('.py')):continue
            path=base/name;digest=hashlib.sha256(path.read_bytes()).hexdigest();assert digest==hashlib.sha256(z.read(name)).hexdigest();records.append(dict(path=name,sha256=digest))
    versions={k:m.version(k) for k in ['tabicl','torch','numpy','pandas','scipy','scikit-learn','statsmodels','einops','lightgbm','joblib','threadpoolctl','patsy','psutil','matplotlib']}
    out=dict(passed=True,python=sys.version,versions=versions,torch_build=torch.__version__,cuda_build=torch.version.cuda,own_python=sys.executable,tabicl_source=str(Path(tabicl.__file__).resolve()),torch_source=str(Path(torch.__file__).resolve()),installed_code_matches_official_wheel=True,installed_source_sha256=records,weights_path=str(ROOT/'checkpoint'/p['model']['filename']),CUDA_work_performed=False)
    (ROOT/'environment_audit.json').write_text(json.dumps(out,indent=2)+'\n');print('ENVIRONMENT_CODE_AUDIT_PASS',len(records))
if __name__=='__main__':main()
