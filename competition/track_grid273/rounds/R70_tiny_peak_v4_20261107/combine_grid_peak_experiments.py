"""Link independently trained tabular/CNN experts without duplicating weights."""
import argparse
import json
import os
from pathlib import Path
from experiment import sha,write

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('tabular','context','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--origins',nargs='+',type=int,required=True)
    args=p.parse_args()
    families=dict(tabular=args.tabular,context=args.context)
    sources={k:json.loads((v/'plan.json').read_text()) for k,v in families.items()}
    assert all(s['seeds']==[1903,2730] and s['checkpoints']==[200,600] for s in sources.values())
    args.output.mkdir(parents=True,exist_ok=True)
    plan=dict(variants=[v+'_'+f for f in families for v in ('shared','embedded')],
        seeds=[1903,2730],checkpoints=[200,600],steps=600,origins=[861,1150,1439,1728],
        independent_training=False,combines_existing_gpu_models=True,
        source_plans={k:sha(v/'plan.json') for k,v in families.items()},source_sha256=sha(Path(__file__)))
    plan_path=args.output/'plan.json'
    if plan_path.exists():
        assert json.loads(plan_path.read_text())==plan
    else:
        write(plan_path,plan)
    links=[]
    for origin in args.origins:
        folder=args.output/str(origin); folder.mkdir(exist_ok=True)
        for family,root in families.items():
            for variant in ('shared','embedded'):
                for seed in (1903,2730):
                    for step in (200,600):
                        original=f'{variant}_{seed}_{step}'
                        alias=f'{variant}_{family}_{seed}_{step}'
                        for suffix in ('.pt','.npz','.json'):
                            source=(root/str(origin)/(original+suffix)).resolve(strict=True)
                            target=folder/(alias+suffix)
                            if target.is_symlink():
                                assert target.resolve()==source
                            else:
                                assert not target.exists()
                                target.symlink_to(os.path.relpath(source,target.parent.resolve()))
                            links.append(dict(target=str(target),source=str(source),sha256=sha(source)))
    write(args.output/('links_'+'_'.join(map(str,args.origins))+'.json'),links)
    print(json.dumps(dict(linked_files=len(links),origins=args.origins)),flush=True)

if __name__=='__main__':
    main()
