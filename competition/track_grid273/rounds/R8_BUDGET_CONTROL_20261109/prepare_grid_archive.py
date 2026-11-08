"""Collect cached replay dependencies and exact reused model weights."""
import argparse, hashlib, importlib.metadata, json, shutil
from pathlib import Path

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--gridroot',type=Path,required=True);a=ap.parse_args()
    dest=a.root/'dependencies';dest.mkdir(exist_ok=True)
    def copy(src,rel):
        d=dest/rel;d.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,d)
    for p in (a.gridroot/'input').glob('*.py'):copy(p,Path('gridroot/input')/p.name)
    for p in (a.gridroot/'input/data').glob('*.csv'):copy(p,Path('gridroot/input/data')/p.name)
    for name in ('v5_reference_windows_20261107','r8_aligned_20261107'):
        for p in (a.gridroot/name).iterdir():
            if p.is_file():copy(p,Path('gridroot')/name/p.name)
    for p in (a.gridroot/'r8_v5_fusion_v6_20261107').glob('*.json'):copy(p,Path('v6_original')/p.name)
    copy(a.gridroot/'r8_v5_fusion_v6_20261107/grid273_R8_V5_FUSION_V6.csv',Path('v6_original/grid273_R8_V5_FUSION_V6.csv'))
    old=json.loads((a.gridroot/'r8_aligned_20261107/audit.json').read_text())
    for row in old['origins'].values():
        for s in row['seeds']:
            p=Path(s['checkpoint_path']);assert sha(p)==s['checkpoint_sha256']
            copy(p,Path('gridroot')/p.relative_to(a.gridroot))
    src=a.gridroot/'r8_source_20261107/portal_routes_20261031'
    for p in src.glob('*.py'):copy(p,Path('gridroot/r8_source_20261107/portal_routes_20261031')/p.name)
    for name in ('chronos/raw','toto1b/log_joint'):
        for f in ('quantiles.npy','complete.json'):
            rel=Path('rebuilt/foundation/fwd')/name/'1728'/f;copy(a.gridroot/rel,Path('gridroot')/rel)
    for o in (861,1150,1439,1728):
        rel=Path('rebuilt/predictions')/str(o)/'grand_pareto_5m.npy';copy(a.gridroot/rel,Path('gridroot')/rel)
    env={}
    for n in ('numpy','pandas','scipy','torch','xgboost','lightgbm'):
        try:env[n]=importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:pass
    (a.root/'RUNTIME_VERSIONS.json').write_text(json.dumps(env,indent=2)+'\n')
    files=[dict(path=str(p.relative_to(dest)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(dest.rglob('*')) if p.is_file()]
    (a.root/'DEPENDENCIES_MANIFEST.json').write_text(json.dumps(dict(files=files),indent=2)+'\n')
    print(json.dumps(dict(dependency_files=len(files),bytes=sum(p['bytes'] for p in files))))
if __name__=='__main__':main()
