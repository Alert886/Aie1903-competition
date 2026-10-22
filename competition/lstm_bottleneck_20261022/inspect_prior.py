"""Source-only mechanism deduplication; unknown names skipped before stat."""
import hashlib,json,os,re
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
SKIP={'runs','output','records','source_snapshots','revisions','prebinding_snapshots','replay_inputs','data','tests','__pycache__','node_modules'}
EXTRA={'damping_20261019','level_memory_20261019','volatility_subsets_20261019','amplitude_20261019','scale_probe_20261019'}
TERMS={'information_bottleneck':r'\bVIB\b|\bNVIB\b|information.?bottleneck|variational.?bottleneck|TimeSieve|信息瓶颈',
       'latent_regularization':r'kl_div|kl_divergence|reparameteri[sz]|posterior|logvar|log_var|\bVAE\b',
       'related_prior':r'FreDF|DILATE|mixup|SAM|SWA|orthogonal|masked|冻结编码器'}

def walk(path):
    with os.scandir(path) as entries:
        for e in sorted(entries,key=lambda x:x.name):
            if e.name.startswith('.') or e.name in SKIP:continue
            if e.is_dir(follow_symlinks=False):yield from walk(Path(e.path))
            elif (Path(e.name).suffix in {'.py','.md'} or e.name in {'protocol.json','protocol_draft.json','proposal.json'}) and e.is_file(follow_symlinks=False):yield Path(e.path)

def main():
    roots=[]
    with os.scandir(PROJECT) as entries:
        for e in entries:
            if e.name.startswith('.') or e.name==ROOT.name:continue
            if (e.name.startswith('lstm_') or e.name in EXTRA) and e.is_dir(follow_symlinks=False):roots.append(Path(e.path))
    rows=[]
    for root in sorted(roots):
        for p in walk(root):
            raw=p.read_bytes();lines=raw.decode('utf-8-sig',errors='replace').splitlines()
            hits={k:[{'line':i,'text':line[:260]} for i,line in enumerate(lines,1) if re.search(pattern,line,re.I)] for k,pattern in TERMS.items()}
            rows.append(dict(path=p.relative_to(PROJECT).as_posix(),sha256=hashlib.sha256(raw).hexdigest(),matches={k:v[:8] for k,v in hits.items() if v}))
    out=dict(scope='Only source/protocol/README; excludes runs and unknown entries before stat. No score or model read.',folders=[r.name for r in sorted(roots)],files=rows)
    (ROOT/'research').mkdir(exist_ok=True)
    (ROOT/'research/prior_inventory.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(dict(folders=len(roots),files=len(rows),information_bottleneck_hits=[r for r in rows if 'information_bottleneck' in r['matches']],latent_regularization_hits=[r for r in rows if 'latent_regularization' in r['matches']]),ensure_ascii=False))

if __name__=='__main__':main()
