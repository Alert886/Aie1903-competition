"""Summarize the separately frozen proposal without any new fitting."""
from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    a=read(R/'runs/independent_audit.json');assert a['passed']
    row=read(R/'runs/confirmation.json')['candidates'][0];p=row['published']['all'];t=row['target']['all']
    out=dict(status='completed',qualifies_upgrade=row['qualifies_upgrade'],one_percent_met=row['one_percent_met'],
        published_all=p,target_all=t,optimizer_converged=False,no_new_fitting=True,
        evidence_sha256={str(n):sha(R/n) for n in ['protocol.json','runs/frozen.json','runs/confirmation.json','runs/independent_audit.json']})
    (R/'delivery_summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    path=R/'README.md';text=path.read_text(encoding='utf-8').split('<!-- COMPLETED_RESULT -->')[0].rstrip()
    text+=f"\n\n<!-- COMPLETED_RESULT -->\n## 固定配方的完整结果\n\n六个历史区间相对本轮稳定版平均误差下降 {p['mean_gain_percent']:.6f}%，{p['metric_wins']}/5 项平均指标改善、{p['fold_wins']}/6 个窗口整体改善。相对固定旧目标下降 {t['mean_gain_percent']:.6f}%。保留资格：{'通过' if row['qualifies_upgrade'] else '未通过'}。\n\n正数为改善，负数为退步。源码与原始失败记录未改，未根据后续区间重新拟合。详细结果见 runs/confirmation.json；独立重算见 runs/independent_audit.json。\n"
    path.write_text(text,encoding='utf-8')
    records={}
    for parent,dirs,names in __import__('os').walk(R):
        dirs[:]=[d for d in dirs if not d.startswith(('.!!!','.venv','__pycache__'))]
        for name in names:
            if name.startswith('.!!!') or name=='delivery_manifest.json':continue
            file=Path(parent)/name
            if file.suffix in {'.zip','.pyc'}:continue
            records[file.relative_to(R).as_posix()]=dict(sha256=sha(file),bytes=file.stat().st_size)
    (R/'delivery_manifest.json').write_text(json.dumps(dict(status='closed',files=records),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('ACTUAL_FOUR_CLOSED',row['qualifies_upgrade'])
if __name__=='__main__':main()
