"""Read-only provenance scan and metadata of inspected official source files."""
import hashlib,json,os,re,urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
PATTERN=r'\bSAM\b|\bASAM\b|\bSWA\b|\bEMA\b|sharpness.aware|stochastic.weight.averag|exponential.moving.averag|AveragedModel|swa_utils'
URLS=['https://raw.githubusercontent.com/google-research/sam/main/sam_jax/training_utils/flax_training.py',
    'https://raw.githubusercontent.com/timgaripov/swa/master/utils.py',
    'https://raw.githubusercontent.com/shi27feng/ASAM/master/asam.py']


def main():
    previous=sorted(p for p in PROJECT.iterdir() if p.is_dir() and p.name.startswith(('lstm','pure')) and p!=ROOT)
    files={};matches=[]
    for parent in previous:
        for folder,dirs,names in os.walk(parent):
            dirs[:]=[n for n in dirs if n not in ['.git','.venv','__pycache__','records'] and not n.startswith('.!!!')]
            for name in names:
                if name.startswith('.!!!') or not (name.endswith('.py') or name=='README.md' or (name.endswith('.json') and 'protocol' in name)):continue
                p=Path(folder)/name;raw=p.read_bytes();rel=str(p.relative_to(PROJECT)).replace('\\','/')
                files[rel]=hashlib.sha256(raw).hexdigest()
                for i,line in enumerate(raw.decode('utf-8',errors='replace').splitlines(),1):
                    found=re.findall(PATTERN,line,re.I)
                    if found:matches.append({'path':rel,'line':i,'matched_tokens':found})
    sources=[]
    for url in URLS:
        with urllib.request.urlopen(url,timeout=30) as response:content=response.read()
        sources.append({'url':url,'bytes':len(content),'sha256':hashlib.sha256(content).hexdigest(),'executed':False,'copied_into_training':False})
    result={'scanned_directories':[p.name for p in previous],'pattern':PATTERN,'scanned_file_sha256':files,
        'matches':matches,'official_source_reads':sources,'no_candidate_predictions_read':True}
    out=ROOT/'runs/research_record.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'directories':len(previous),'files':len(files),'matches':len(matches),'official_sources':sources}))


if __name__=='__main__':main()
