"""Copy a new training input mirror, excluding all trained weights/results."""
import argparse,json,shutil
from pathlib import Path
import runner as r
def main(destination):
    protocol=r.validate();target=Path(destination).resolve();assert not target.exists(),'Choose a new directory'
    paths={r.PROJECT/name for name in r.stamp()};paths.update(r.PROJECT/name for name in protocol['reference_dev_hashes'])
    paths.update(r.ROOT.glob('*.py'));paths.update([r.ROOT/'runs/registration.json',r.ROOT/'runs/gpu_authorization.json',r.ROOT/'runs/cpu_checks.json',r.ROOT/'run_dev.sh'])
    paths.update(p for p in (r.ROOT/'runs/features').rglob('*') if p.suffix in {'.npz','.json'})
    data=r.a.Data();paths.update([data.train_path,data.test_path]);copies={}
    for source in sorted(paths):
        rel=source.relative_to(r.PROJECT);dst=target/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dst)
        assert r.a.sha(source)==r.a.sha(dst);copies[str(rel).replace('\\','/')]=r.a.sha(dst)
    r.a.write_json(target/'reproduction_inputs.json',{'source_protocol_sha256':r.a.sha(r.ROOT/'protocol.json'),'copied_sha256':copies,'trained_weights_or_new_predictions_copied':False,'historical_reference_dev_predictions_copied':6})
    print(json.dumps({'project':str(target),'files':len(copies),'trained_weights_copied':False}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-dir',required=True);args=p.parse_args();main(args.project_dir)
