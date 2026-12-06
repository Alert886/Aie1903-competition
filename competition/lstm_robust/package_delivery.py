from pathlib import Path
import zipfile,json,hashlib
ROOT=Path(__file__).resolve().parent;workspace=ROOT.parent
out=ROOT/'runs/aie1903_robust_fusion_delivery_20261012.zip'
files=[p for p in ROOT.rglob('*') if p.is_file()]
for directory in ['lstm_scratch/lstm_lab','lstm_scratch/data','lstm_scratch/runs/main/reference']:
    files.extend(p for p in (workspace/directory).rglob('*') if p.is_file())
files.append(workspace/'lstm_scratch/runs/main/budget.json')
files.append(workspace/'forecast/research_round5_20261012/extension/cell_217_round5_candidate.csv')
records={}
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
    for p in sorted(set(files)):
        if '__pycache__' in p.parts or p.suffix in ['.gz','.zip','.pyc','.tmp']:continue
        if p.suffix=='.pt' and ('log_metric25' not in p.parts or p.name!='step0300.pt'):continue
        name=p.relative_to(workspace).as_posix();content=p.read_bytes();archive.writestr(name,content)
        records[name]={'sha256':hashlib.sha256(content).hexdigest(),'bytes':len(content)}
    archive.writestr('DELIVERY_MANIFEST.json',json.dumps({'files':records,'scope':'Current experiment, selected weights, dataset, aligned reference caches and enhanced foundation candidate. Prior full projects needed only for rerunning earlier diagnostic comparisons. Environments and foundation model weights excluded.','submitted':False},indent=2))
with zipfile.ZipFile(out) as archive:
    for name,record in records.items():assert hashlib.sha256(archive.read(name)).hexdigest()==record['sha256']
result={'files':len(records),'bytes':out.stat().st_size,'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'every_entry_verified':True}
(ROOT/'runs/delivery_archive.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)
