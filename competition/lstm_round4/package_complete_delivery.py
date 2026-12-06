from pathlib import Path
import zipfile,json,hashlib
ROOT=Path(__file__).resolve().parent
workspace=ROOT.parent
out=ROOT/'runs/aie1903_lstm_and_hybrid_complete_20261012.zip'
records={}
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
    projects=['lstm_scratch','lstm_research','lstm_refinement','lstm_round4','lstm_hybrid','forecast/research_round5_20261012','forecast/research_round4_20261012/lora_gpu_verified']
    files=[p for project in projects for p in (workspace/project).rglob('*') if p.is_file()]
    # Latest foundation reproduction also imports these existing source/data files.
    extra=[workspace/'forecast/common.py',workspace/'forecast/research_round4_20261012/pilot.py',workspace/'forecast/research_round4_20261012/plan.json',workspace/'forecast/research_round3_20260924/fast_io_exact.py',workspace/'forecast/research_round3_20260924/fast_io.py',workspace/'forecast/research_round4_20261012/lora_trial.py',workspace/'forecast/research_round4_20261012/verify_lora.py']
    extra+=list((workspace/'forecast/data').glob('cell_217_*.csv'))
    files += [p for p in extra if p.exists()]
    original=workspace/'forecast/results/cell_217_candidate.csv'
    if original.exists(): files.append(original)
    for path in sorted(files):
        relative=path.relative_to(workspace)
        if any(part in ['__pycache__','.venv','.git'] for part in relative.parts): continue
        if path.suffix in ['.zip','.gz','.tmp','.pyc'] or path.name.endswith('.lock') and path.name=='budget.lock': continue
        if path.suffix=='.pt' and ('final_models' not in relative.parts or path.name!='best.pt'): continue
        content=path.read_bytes(); name=relative.as_posix()
        records[name]={'sha256':hashlib.sha256(content).hexdigest(),'bytes':len(content)}
        archive.writestr(name,content)
    archive.writestr('DELIVERY_MANIFEST.json',json.dumps({'stage':'round4','files':records,'submitted':False,
        'environments_and_foundation_weights_included':False,'intermediate_checkpoints_remain_on_server':True},ensure_ascii=False,indent=2))
with zipfile.ZipFile(out) as archive:
    for name,record in records.items():
        assert hashlib.sha256(archive.read(name)).hexdigest()==record['sha256'],name
result={'path':str(out),'files':len(records),'bytes':out.stat().st_size,'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'every_entry_verified':True}
(ROOT/'runs/complete_delivery.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False))
