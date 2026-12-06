"""Read-only experiment status; training and frozen files are never modified."""
from pathlib import Path
import json
from research.common import ROOT,BUDGET,read_json
out=ROOT/'runs/main'
phases={}
for phase,total in [('main',16),('phase2',4)]:
    p=ROOT/'runs'/phase/'screening.json'
    rows=read_json(p) if p.exists() else []
    phases[phase]={'screened':len(rows),'registered':total,'top3':[
        {'name':r['config']['name'],'relative_mean':r['rank_key'][0]} for r in rows[:3]]}
status={'phases':phases,'stage':'search','submitted':False}
if (out/'candidates.json').exists(): status['stage']='stability'; status['leading_candidate']=read_json(out/'candidates.json')[0]['name']
if (out/'frozen.json').exists(): status['stage']='frozen'; status['selection']=read_json(out/'frozen.json')['selected']['name']
if (out/'reports/result.json').exists():
    result=read_json(out/'reports/result.json'); status['stage']='complete'
    status.update({k:result[k] for k in ['retained_previous','difference_from_fusion_percent','total_occupied_gpu_hours']})
else: status['reserved_gpu_stage_hours']=sum(read_json(BUDGET)['charged_seconds'].values())/3600
logs=[p for p in [ROOT/'iteration.log',ROOT/'phase2.log'] if p.exists() and p.stat().st_size]
if logs: status['last_log_line']=max(logs,key=lambda p:p.stat().st_mtime).read_text(encoding='utf-8').splitlines()[-1][:250]
print(json.dumps(status,ensure_ascii=False,indent=2))
