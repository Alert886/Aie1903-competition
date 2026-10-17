"""Close an audited run, preserve all failures, and hash the shareable research files."""
from pathlib import Path
import hashlib,json,sys,subprocess
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    subprocess.run([sys.executable,str(ROOT/'summarize.py')],check=True)
    summary=read(ROOT/'runs/delivery_summary.json');audit=read(ROOT/'runs/independent_audit.json')
    assert audit['passed'] and not audit['confirmation_pending']
    assert audit['frozen_sha256']==sha(ROOT/'runs/frozen.json')
    frozen=read(ROOT/'runs/frozen.json');assert audit['selected']==[r['name'] for r in frozen['selected']]
    lines=['<!-- COMPLETED_RESULT -->','## 本轮完成结果','',summary['conclusion'],'',f"54 组拟合中，可冻结候选为 {summary['development_eligible']} 个；最终升级：{'是' if summary['upgrade'] else '否'}；达到相对旧目标 1%：{'是' if summary['one_percent_goal'] else '否'}。",'', '以下为各家族开发阶段相对**已发布方案**平均误差最小的拟合，仅供诊断；未通过规则的行不能作为升级。','', '| 家族 | 配方 | 平均误差下降 | 改善指标数 | 改善窗口数 | 合格 |','|---|---|---:|---:|---:|---|']
    for family,rows in summary['best_per_family_diagnostic'].items():
        for row in rows:
            p=row['published'];lines.append(f"| {family} | `{row['name']}` | {p['mean_gain_percent']:.6f}% | {p['metric_wins']}/5 | {p['fold_wins']}/3 | {'是' if row['eligible_for_freeze'] else '否'} |")
    lines+=['','正数表示误差降低，负数表示退步。仅校准对照、零专家权重及优化约束未通过者全部保留；确认区间不参与新权重选择。','']
    path=ROOT/'README.md';text=path.read_text(encoding='utf-8').split('<!-- COMPLETED_RESULT -->')[0].rstrip()+'\n\n'+'\n'.join(lines);path.write_text(text,encoding='utf-8')
    records=[]
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file():continue
        rel=p.relative_to(ROOT);parts=rel.parts
        if p.name=='delivery_manifest.json' or any(x in ['checkpoint','__pycache__','.git'] or x.startswith(('.venv','.!!!')) for x in parts):continue
        if p.suffix in ['.zip','.whl','.pyc'] or p.name in ['remote.py','remote_session.py']:continue
        records.append(dict(path=rel.as_posix(),bytes=p.stat().st_size,sha256=sha(p)))
    manifest=dict(status='closed_no_further_edits',files=records,file_count=len(records),upgrade=summary['upgrade'],one_percent_goal=summary['one_percent_goal'],summary_sha256=sha(ROOT/'runs/delivery_summary.json'),independent_audit_sha256=sha(ROOT/'runs/independent_audit.json'),checkpoint_shared=False,research_caches_include_original_license=True,excludes=['checkpoint','venv','__pycache__','.!!!*','*.whl','*.zip','remote_session.py'],historical_not_blind=True)
    target=ROOT/'delivery_manifest.json';target.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print('DELIVERY_MANIFEST',len(records),sha(target))
if __name__=='__main__':main()
