"""Create a new mirror with pinned inputs and seed42 reuse; no new-seed outputs."""
import argparse,json,shutil
from pathlib import Path
import seeds as s


def main(destination):
    p=s.validate();target=Path(destination).resolve();assert not target.exists(),'Choose a new directory'
    paths={s.PROJECT/name for name in s.stamp()}
    paths.update(s.PROJECT/name for name in p['reused_seed42_sha256'])
    paths.update(s.PROJECT/name for name in p['reference_dev_hashes'])
    paths.update(s.ROOT.glob('*.py'))
    paths.update([s.ROOT/'runs/registration.json',s.ROOT/'runs/gpu_authorization.json'])
    copies={}
    for source in sorted(paths):
        rel=source.relative_to(s.PROJECT);dst=target/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dst)
        assert s.a.sha(source)==s.a.sha(dst);copies[str(rel).replace('\\','/')]=s.a.sha(dst)
    data=s.a.Data()
    for source in [data.train_path,data.test_path]:
        dst=target/'lstm_scratch/data'/source.name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dst)
        assert s.a.sha(source)==s.a.sha(dst);copies[str(dst.relative_to(target)).replace('\\','/')]=s.a.sha(dst)
    s.a.write_json(target/'reproduction_inputs.json',{'source_protocol_sha256':s.a.sha(s.ROOT/'protocol.json'),'copied_sha256':copies,
        'new_seed_weights_or_results_copied':False,'old_seed42_models_intentionally_reused':6})
    print(json.dumps({'project':str(target),'files':len(copies),'new_seed_results_copied':False}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-dir',required=True);args=p.parse_args();main(args.project_dir)
