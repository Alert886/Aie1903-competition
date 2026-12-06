"""Install only the three pinned wheels in a new environment; old torch stays read-only."""
from pathlib import Path
import sys,json,hashlib,subprocess
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    assert sys.platform=='linux';old=PROJECT/'.venv-tirex2';new=PROJECT/'.venv-sundial';receipt=json.loads((ROOT/'download_receipt.json').read_text())
    existing=subprocess.check_output([str(old/'bin/python'),'-c','import torch; print(torch.__version__)'],text=True).strip()
    if not new.exists():subprocess.run([str(PROJECT/'innovation_20261018/bootstrap/bin/uv'),'venv','--python',str(old/'bin/python'),str(new)],check=True)
    sites=list((new/'lib').glob('python*/site-packages'));oldsites=list((old/'lib').glob('python*/site-packages'));assert len(sites)==len(oldsites)==1
    (sites[0]/'existing_readonly_dependencies.pth').write_text(str(oldsites[0])+'\n')
    wheels=[]
    for w in receipt['wheels']:
        path=ROOT/'wheels'/w['filename'];assert path.stat().st_size==w['bytes'] and sha(path)==w['sha256'];wheels.append(str(path))
    subprocess.run([str(PROJECT/'innovation_20261018/bootstrap/bin/uv'),'pip','install','--python',str(new/'bin/python'),'--no-deps',*wheels],check=True)
    after=subprocess.check_output([str(old/'bin/python'),'-c','import torch; print(torch.__version__)'],text=True).strip();assert after==existing
    subprocess.run([str(new/'bin/python'),'-c','import torch,transformers,tokenizers,huggingface_hub; print(torch.__version__,transformers.__version__,tokenizers.__version__,huggingface_hub.__version__)'],check=True)
    (ROOT/'bootstrap_receipt.json').write_text(json.dumps(dict(old_torch_before=existing,old_torch_after=after,isolated_environment='.venv-sundial',read_only_dependency_path='.venv-tirex2/lib/python3.12/site-packages',installed_wheels=receipt['wheels']),indent=2))
if __name__=='__main__':main()
