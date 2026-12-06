"""Inspect official public metadata and source only; no model inference."""
from pathlib import Path
import urllib.request,json,hashlib,zipfile,io
ROOT=Path(__file__).resolve().parent
def fetch(url):
    req=urllib.request.Request(url,headers={'User-Agent':'aie1903-reproducible-research'})
    with urllib.request.urlopen(req,timeout=60) as f:return f.read()
def write(name,obj):(ROOT/'metadata'/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def main():
    (ROOT/'metadata').mkdir(parents=True,exist_ok=True)
    github=json.loads(fetch('https://api.github.com/repos/theforecastingcompany/tfc-t0/commits/main'));commit=github['sha'];write('github_commit.json',github)
    hf=json.loads(fetch('https://huggingface.co/api/models/theforecastingcompany/t0-gamma?blobs=true'));write('huggingface_model.json',hf)
    pypi=json.loads(fetch('https://pypi.org/pypi/tfc-t0/json'));write('pypi.json',pypi)
    data=fetch(f'https://codeload.github.com/theforecastingcompany/tfc-t0/zip/{commit}')
    archive=ROOT/'metadata'/f'tfc-t0-{commit}.zip';archive.write_bytes(data)
    vendor=ROOT/'vendor';vendor.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            dest=(vendor/info.filename).resolve();assert dest.is_relative_to(vendor.resolve())
        z.extractall(vendor)
    cfg=fetch(f"https://huggingface.co/theforecastingcompany/t0-gamma/resolve/{hf['sha']}/config.json")
    (ROOT/'metadata/model_config.json').write_bytes(cfg)
    summary=dict(source_commit=commit,source_archive_sha256=hashlib.sha256(data).hexdigest(),model_revision=hf['sha'],license=hf.get('cardData',{}).get('license'),
        config_sha256=hashlib.sha256(cfg).hexdigest(),pypi_version=pypi['info']['version'],requires_dist=pypi['info'].get('requires_dist'),files=hf['siblings'])
    write('summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
