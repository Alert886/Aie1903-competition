from pathlib import Path
import zipfile,json,hashlib
ROOT=Path(__file__).resolve().parent
destination=ROOT.parent/'aie1903_lstm_refinement_results.zip'
records={}
with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file(): continue
        relative=path.relative_to(ROOT)
        if any(p in ['__pycache__','.venv'] for p in relative.parts): continue
        if path.suffix in ['.zip','.gz','.tmp']: continue
        if path.suffix=='.pt' and ('final_models' not in relative.parts or path.name!='best.pt'): continue
        name='lstm_refinement/'+relative.as_posix()
        content=path.read_bytes()
        records[name]={'sha256':hashlib.sha256(content).hexdigest(),'bytes':len(content)}
        archive.writestr(name,content)
    archive.writestr('REFINEMENT_MANIFEST.json',json.dumps({'files':records},ensure_ascii=False,indent=2))
print(json.dumps({'archive':str(destination),'files':len(records),'bytes':destination.stat().st_size,'sha256':hashlib.sha256(destination.read_bytes()).hexdigest()}))
