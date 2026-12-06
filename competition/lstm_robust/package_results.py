from pathlib import Path
import json,zipfile,hashlib,importlib.metadata as md
from research.common import ROOT,BASE,read_json,write_json
selected=read_json(ROOT/'runs/steps/frozen.json')['selected']
write_json(ROOT/'runs/environment.json',{'versions':{n:md.version(n) for n in ['torch','numpy','pandas','chronos-forecasting','transformers']},
    'locked_environment':str(BASE/'.venv'),'dependencies_changed':False,'foundation_pretraining_cost':'unknown'})
out=ROOT.parent/'aie1903_lstm_robust_results.zip';records={}
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file() or '__pycache__' in p.parts or p.suffix in ['.zip','.gz','.pyc','.tmp']:continue
        relative=p.relative_to(ROOT)
        if p.suffix=='.pt' and (selected['config']['name'] not in relative.parts or p.stem!=f"step{selected['steps']:04}"):continue
        content=p.read_bytes();name='lstm_robust/'+relative.as_posix();z.writestr(name,content)
        records[name]={'sha256':hashlib.sha256(content).hexdigest(),'bytes':len(content)}
    z.writestr('ROBUST_MANIFEST.json',json.dumps({'files':records,'submitted':False},indent=2))
print(json.dumps({'path':str(out),'bytes':out.stat().st_size,'files':len(records),'sha256':hashlib.sha256(out.read_bytes()).hexdigest()}),flush=True)
