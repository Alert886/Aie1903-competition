"""New isolated CPU/GPU runtime; existing torch environment is read-only."""
from pathlib import Path
import subprocess,json,sys
ROOT=Path(__file__).resolve().parent;P=ROOT.parent;ENV=P/'.venv-tabicl'
def main():
    assert not ENV.exists(),'Never mutate an existing environment with this bootstrap'
    source=P/'.venv-tirex2';uv=P/'innovation_20261018/bootstrap/bin/uv'
    subprocess.run([str(uv),'venv','--python',str(source/'bin/python'),str(ENV)],check=True)
    target=next((ENV/'lib').glob('python*/site-packages'));shared=next((source/'lib').glob('python*/site-packages'))
    (target/'aie1903_readonly_shared.pth').write_text(str(shared)+'\n')
    wheel=ROOT/'research/tabicl-2.2.0-py3-none-any.whl';assert wheel.exists()
    versions=['scikit-learn==1.8.0','statsmodels==0.14.6','einops==0.8.2','joblib==1.5.3','threadpoolctl==3.6.0','patsy==1.0.2','psutil==7.2.2','lightgbm==4.7.0']
    subprocess.run([str(uv),'pip','install','--python',str(ENV/'bin/python'),'--no-deps',str(wheel),*versions],check=True)
    print('ISOLATED_TABICL_READY',str(ENV/'bin/python'),flush=True)
if __name__=='__main__':main()
