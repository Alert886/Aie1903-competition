import hashlib,json,shutil
from pathlib import Path
ROOT=Path(__file__).parent;OLD=Path('E:/aie1903/grid273_micro_fusion_20261106');REPO=Path('E:/aie1903/github_sync_20261105')
inputs=ROOT/'inputs';inputs.mkdir(exist_ok=True)
history=json.loads((OLD/'competition_official_history_20261107.json').read_text())['grid273']['records']
paths={'R70':REPO/'competition/track_grid273/submissions/grid273_R70_SEVEN_FAMILY_GRAND_PARETO.csv',
       'R75':REPO/'competition/track_grid273/submissions/grid273_R75_BAYES_CONSENSUS_PARETO_BALANCED.csv',
       'R16':REPO/'competition/track_grid273/rounds/R16_round16_grid273_20261102/submissions/grid273_FULL_FUSION_ROUND16.csv',
       'R19':REPO/'competition/track_grid273/rounds/R19_round19_active_20261103/submissions/grid273_FULL_FUSION_ROUND19.csv',
       'R8':OLD/'R8_recovered_20261107/grid273_MAPE_ONLY_LSTM_GEO_3SEEDS.csv',
       'GPU1':OLD/'grid273_R70_GPU_GUARDED.csv','V2':OLD/'grid273_R70_GPU_BALANCED_V2.csv','V5':OLD/'grid273_COVERAGE_V5.csv'}
known={'R70':'d21356a32bfbd0497519e13acc030edadbde21a83bd5ddfd3632017aeeb9a7f2',
       'R8':'5b129807f626d8232dc3693a16c0c05ba464923a83f110eae68c948b95410683',
       'V5':'69e5e7b11171d3c59c991a4baf5e917552c3fe1a541908db1d8a4917698a824f',
       'V2':'fb8910bb4d43b5452a2cf8988ded71eca5c42bb80c756969132d2e1dcb742605'}
records=[]
for name in ('R70','R75','R16','R19','R8','GPU1','V2','V5'):
    source=paths[name];raw=source.read_bytes();digest=hashlib.sha256(raw).hexdigest()
    if name in known:assert digest==known[name],(name,digest)
    old=next(r for r in history if r['version']==name);assert old['filename']==source.name
    shutil.copyfile(source,inputs/source.name)
    records.append(dict(name=name,filename=source.name,metrics=list(old['metrics'].values()),sha256=digest,submitted_at=old['submitted_at']))
(inputs/'scored_files.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf-8',newline='\n')
print(json.dumps(dict(files=len(records),baseline='V5',scale_reference='R70')))
