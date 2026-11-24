"""Install the one missing adapter dependency without changing shared runtimes."""
import sys,json,subprocess,hashlib,importlib.metadata
from pathlib import Path
HERE=Path(__file__).resolve().parent
ENV=HERE/'env'
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    if (HERE/'SETUP_TERMINAL.json').exists():raise FileExistsError('Setup already attempted')
    if not (ENV/'bin/python').exists():subprocess.run(['/opt/aie-train/bin/python','-m','venv',str(ENV)],check=True)
    site=ENV/'lib/python3.12/site-packages';assert site.exists()
    parents=['/root/aie1903/aggregate_gls_20261111/env/lib/python3.12/site-packages','/opt/aie-train/lib/python3.12/site-packages']
    assert all(Path(p).is_dir() for p in parents);(site/'existing_chronos_runtime.pth').write_text('\n'.join(parents)+'\n')
    python=str(ENV/'bin/python');code="import torch,chronos,transformers,importlib.metadata as m; assert torch.__version__=='2.14.1+cu130';assert m.version('chronos-forecasting')=='2.3.2';assert transformers.__version__=='4.57.6';print('EXISTING_DEPENDENCIES_VERIFIED')"
    subprocess.run([python,'-c',code],check=True)
    report=HERE/'dependency_dryrun.json'
    subprocess.run([python,'-m','pip','install','--dry-run','--report',str(report),'peft==0.21.2'],check=True)
    items=json.loads(report.read_text())['install'];names=[x['metadata']['name'].lower().replace('_','-') for x in items]
    forbidden={'torch','numpy','pandas','transformers','chronos-forecasting','accelerate'}
    assert not any(n in forbidden or n.startswith('nvidia-') for n in names),names
    subprocess.run([python,'-m','pip','install','peft==0.21.2'],check=True)
    subprocess.run([python,'-c',code+";import peft;assert peft.__version__=='0.21.2';print('PEFT_READY')"],check=True)
    write(HERE/'SETUP_TERMINAL.json',{'status':'complete','installed_names':names,'reused_dependency_paths':parents,
        'shared_environments_modified':False,'model_downloaded':False,'new_environment':str(ENV)})
if __name__=='__main__':
    try:main()
    except Exception as e:write(HERE/'SETUP_TERMINAL.json',{'status':'failed','error':repr(e),'model_training_started':False});raise
