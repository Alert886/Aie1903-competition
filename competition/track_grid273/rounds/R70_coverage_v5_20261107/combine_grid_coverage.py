"""Link median/mean-anchor models while retaining each real checkpoint source."""
import argparse,json,os
from pathlib import Path
from experiment import sha,write

def main():
    p=argparse.ArgumentParser()
    for n in ('median','mean','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--origins',type=int,nargs='+',required=True);a=p.parse_args()
    families=dict(median=a.median,mean=a.mean)
    a.output.mkdir(parents=True,exist_ok=True)
    plan=dict(variants=[v+'_'+f for f in families for v in ('shared','embedded')],
        seeds=[1903,2730],checkpoints=[200,600],steps=600,origins=[861,1150,1439,1728],
        independent_training=False,first_label=48,
        source_plans={k:sha(v/'plan.json') for k,v in families.items()},
        source_configs={k:sha(v/'coverage_config.json') for k,v in families.items()},source_sha256=sha(Path(__file__)))
    path=a.output/'plan.json'
    if path.exists():assert json.loads(path.read_text())==plan
    else:write(path,plan)
    links=[]
    for origin in a.origins:
        folder=a.output/str(origin);folder.mkdir(exist_ok=True)
        for family,root in families.items():
            for variant in ('shared','embedded'):
                for seed in (1903,2730):
                    for step in (200,600):
                        old=f'{variant}_{seed}_{step}';new=f'{variant}_{family}_{seed}_{step}'
                        for ext in ('.pt','.json','.npz'):
                            source=(root/str(origin)/(old+ext)).resolve(strict=True);target=folder/(new+ext)
                            if target.is_symlink():assert target.resolve()==source
                            else:
                                assert not target.exists();target.symlink_to(os.path.relpath(source,target.parent.resolve()))
                            links.append(dict(target=str(target),source=str(source),sha256=sha(source)))
    write(a.output/('links_'+'_'.join(map(str,a.origins))+'.json'),links)
    print(json.dumps(dict(linked_files=len(links))),flush=True)
if __name__=='__main__':main()
