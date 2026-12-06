"""Create a new minimal self-contained replay mirror, without old model directories."""
import argparse,hashlib,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(destination):
    target=Path(destination);assert not target.exists(),'Choose a new folder'
    names=['predict_frozen.py','trial.py','checks.py','audit.py','protocol.json','runs/registration.json','runs/frozen.json','runs/all_dev_results.json']
    names += [str(p.relative_to(ROOT)) for p in (ROOT/'replay_inputs').rglob('*') if p.is_file() and p.suffix in {'.npy','.json'}]
    names += [str(p.relative_to(ROOT)) for p in (ROOT/'runs/dev_predictions').rglob('*.npy')]
    hashes={}
    for name in names:
        source=ROOT/name;out=target/name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,out);assert sha(out)==sha(source);hashes[name.replace('\\','/')]=sha(out)
    (target/'minimal_replay_manifest.json').write_text(json.dumps(hashes,indent=2)+'\n',encoding='utf-8');print({'files':len(hashes),'old_model_directories_required':False})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--destination',required=True);a=p.parse_args();main(a.destination)
