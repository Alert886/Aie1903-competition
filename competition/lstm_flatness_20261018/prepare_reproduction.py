"""Create a fresh project mirror for a registered rerun; never overwrite a path."""
import argparse,json,shutil
from pathlib import Path
import flatness as f
import evaluate as e


def main(destination):
    f.validate();dst=Path(destination).resolve();assert not dst.exists(),'Choose a new project directory'
    sources=[f.PROJECT/name for name in f.stamp()]
    sources+=list(f.ROOT.glob('*.py'))+[f.ROOT/'runs/registration.json',f.ROOT/'runs/gpu_authorization.json']
    sources+=[f.PROJECT/path/f'{o}.npy' for path in e.REFS.values() for o in f.DEV]
    copies={}
    for source in sorted(set(sources)):
        rel=source.relative_to(f.PROJECT);target=dst/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
        assert f.a.sha(source)==f.a.sha(target);copies[str(rel).replace('\\','/')]=f.a.sha(target)
    data=f.a.Data()
    for source in [data.train_path,data.test_path]:
        target=dst/'lstm_scratch/data'/source.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
        assert f.a.sha(source)==f.a.sha(target);copies[str(target.relative_to(dst)).replace('\\','/')]=f.a.sha(target)
    f.a.write_json(dst/'reproduction_inputs.json',{'source_protocol_sha256':f.a.sha(f.ROOT/'protocol.json'),
        'copied_file_sha256':copies,'old_weights_copied':False,'purpose':'Rerun the identical registered DEV matrix on a new project mirror'})
    print(json.dumps({'project_directory':str(dst),'files':len(copies),'next':'cd lstm_flatness_20261018; python -B checks.py; python -B flatness.py screen; python -B evaluate.py select; python -B audit.py --device cuda'}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-dir',required=True);args=p.parse_args();main(args.project_dir)
