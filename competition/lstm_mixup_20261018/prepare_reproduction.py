"""Create an empty, isolated project mirror for exact-protocol reruns; never overwrite."""
import argparse,json,shutil
from pathlib import Path
import mixup as m
import evaluate as e


def main(destination):
    m.validate();dst=Path(destination).resolve()
    assert not dst.exists(),'Choose a new directory; existing experiments are never removed or overwritten'
    paths=[m.PROJECT/name for name in m.stamp()]
    paths += list(m.ROOT.glob('*.py'))+[m.ROOT/'runs/registration.json']
    paths += [m.PROJECT/name/f'{o}.npy' for name in e.REFS.values() for o in m.DEV]
    copies={}
    for source in sorted(set(paths)):
        rel=source.relative_to(m.PROJECT);target=dst/rel;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target);assert m.a.sha(source)==m.a.sha(target);copies[str(rel).replace('\\','/')]=m.a.sha(target)
    data=m.a.Data()
    for source in [data.train_path,data.test_path]:
        target=dst/'lstm_scratch/data'/source.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
        assert m.a.sha(source)==m.a.sha(target);copies[str(target.relative_to(dst)).replace('\\','/')]=m.a.sha(target)
    report={'source_protocol_sha256':m.a.sha(m.ROOT/'protocol.json'),'source_directory':str(m.ROOT),
        'destination':str(dst),'copied_file_sha256':copies,
        'purpose':'Reproduce the same registered DEV experiment; old model weights and CPU panel caches are not required'}
    m.a.write_json(dst/'reproduction_inputs.json',report)
    print(json.dumps({'project_directory':str(dst),'files':len(copies),
        'next':'cd lstm_mixup_20261018; python -B mixup.py verify; python -B mixup.py prepare; python -B mixup.py screen --device cuda; python -B evaluate.py select'}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-dir',required=True);args=p.parse_args();main(args.project_dir)
