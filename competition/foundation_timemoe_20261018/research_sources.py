"""Read only official metadata and pinned public source; never import downloaded code."""
from pathlib import Path
import json,urllib.request,hashlib
ROOT=Path(__file__).resolve().parent
def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'aie1903-research'}),timeout=90) as r:return r.read()
def save(path,content):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert path.read_bytes()==content
    else:path.write_bytes(content)
def main():
    meta=ROOT/'metadata';meta.mkdir(parents=True,exist_ok=True)
    gh=json.loads(fetch('https://api.github.com/repos/Time-MoE/Time-MoE/commits/main'));save(meta/'github_commit.json',json.dumps(gh,indent=2).encode())
    for name in ['50M','200M']:
        repo='Maple728/TimeMoE-'+name;doc=json.loads(fetch(f'https://huggingface.co/api/models/{repo}?blobs=true'));save(meta/f'{name}_model.json',json.dumps(doc,indent=2).encode());rev=doc['sha']
        files=[]
        for item in doc['siblings']:
            n=item['rfilename']
            if n.endswith('.py') or n in ['config.json','generation_config.json','README.md','LICENSE']:
                content=fetch(f'https://huggingface.co/{repo}/resolve/{rev}/{n}');save(ROOT/'checkpoint'/name/n,content)
                files.append(dict(name=n,bytes=len(content),sha256=hashlib.sha256(content).hexdigest()))
        print(json.dumps(dict(name=name,revision=rev,github_commit=gh['sha'],files=files,weights=[i for i in doc['siblings'] if i['rfilename'].endswith('.safetensors')]),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
