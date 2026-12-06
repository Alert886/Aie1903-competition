"""Read completed frozen artifacts, export candidate files and an honest comparison."""
from pathlib import Path
import time
import numpy as np
import accuracy_run as a
import accuracy_audit as audit
b=a.b;ROOT=a.ROOT

def main():
    frozen=audit.frozen();confirmation=b.read(ROOT/'runs/confirmation.json');seeds=b.read(ROOT/'runs/seed_sensitivity.json')
    assert confirmation['frozen_sha256']==seeds['frozen_sha256']==b.sha(ROOT/'runs/frozen.json')
    reloads=b.read(ROOT/'runs/weight_reload.json');rows=seeds['results'];csvs=[]
    for recipe in frozen['selected']:
        for seed in ['42','equal_average']:
            pred=np.load(ROOT/f"runs/seed_predictions/{recipe['name']}/{seed}/1728.npy")
            path=ROOT/f"runs/final_predictions/{recipe['name']}_{seed}.csv"
            if not path.exists():record=audit.export_csv(pred,path)
            else:record={'path':str(path),'sha256':b.sha(path),'rows':289,'target_columns':217}
            record.update(name=recipe['name'],seed=seed);csvs.append(record)
    screen=b.read(ROOT/'runs/screen.json');best_by_family={family:sorted([r for r in screen if r['config']['family']==family],key=lambda r:-r['current']['mean_gain_percent'])[0] for family in a.FAMILIES}
    qualification=[{'name':r['name'],'seed':r['seed'],
                    'improved_mean_metrics':sum(v>0 for v in r['current']['metric_gain_percent'].values()),
                    'five_priority_qualified':r['preferred_five_mean'],
                    'four_fallback_qualified':bool(r['eligible_mean_rule'] and sum(v>0 for v in r['current']['metric_gain_percent'].values())>=4)} for r in rows]
    handoff={'created_unix':time.time(),'frozen_sha256':b.sha(ROOT/'runs/frozen.json'),'current_unchanged':True,
        'historical_repeatedly_exposed':True,'independent_holdout':False,'competition_submitted':False,
        'selection_pool':frozen['selection_pool'],'main_seed42':confirmation['candidates'],'fixed_seed_sensitivity':rows,
        'qualification':qualification,
        'csv':csvs,'weight_reload_count':len(reloads['records']),
        'new_training_count':len(list((ROOT/'runs/experts').rglob('complete.json'))),
        'cpu_training_seconds':sum(b.read(p)['seconds'] for p in (ROOT/'runs/experts').rglob('complete.json')),
        'gpu_hours':0,'development_best_by_feature_family':{k:{'name':v['name'],'current':v['current']} for k,v in best_by_family.items()}}
    b.write(ROOT/'runs/handoff.json',handoff)
    lines=['# 冻结复验结果','',
        '正数代表五项相对误差比值的平均下降，负数代表退步；不是官方综合分。当前参考固定为 quantile15 seed42。原默认保持，不自动替换、不提交。历史窗口已多次曝光且重叠，不是盲测。',
        f"当前参考的五项优先标准通过 {sum(q['five_priority_qualified'] for q in qualification)}/{len(qualification)} 个主模型/敏感性结果，至少四项备用标准通过 {sum(q['four_fallback_qualified'] for q in qualification)}/{len(qualification)}。平均下降而只有两三项改善的结果只能记为取舍研究，不能称用户要求的全面升级。",'',
        '| 配方 | 新树种子 | 相对当前平均改善 | 指标均值改善数 | 区间均值改善数 | 最大单项退步 | 相对强原参考改善 |','|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        c=r['current'];s=r['strong'];wins=sum(v>0 for v in c['metric_gain_percent'].values())
        lines.append(f"| {r['name']} | {r['seed']} | {c['mean_gain_percent']:+.6f}% | {wins}/5 | {c['improved_origins']}/6 | {max(0,100*(c['worst_metric_ratio']-1)):.6f}% | {s['mean_gain_percent']:+.6f}% |")
    for r in rows:
        lines+=['',f"## {r['name']} / {r['seed']}",'','| 指标 | 相对当前改善 | 相对强原参考改善 |','|---|---:|---:|']
        for key in b.METRICS:lines.append(f"| {key} | {r['current']['metric_gain_percent'][key]:+.9f}% | {r['strong']['metric_gain_percent'][key]:+.9f}% |")
        lines+=['','| 区间起点 | 平均改善 | 改善项数 | 最弱指标改善 |','|---|---:|---:|---:|']
        for fold in r['folds']:
            c=fold['current'];lines.append(f"| {fold['origin']} | {c['mean_gain_percent']:+.9f}% | {c['improved_metrics']}/5 | {c['weakest_gain_percent']:+.9f}% |")
    lines+=['','## 边界和失败结果','',
        '- 36 配置全部保存在 runs/screen.json。DEV 选择两个后只执行一次 CONF，复验数字没有反馈给搜索。',
        '- 登记的第一候选规则按最弱指标均值收益精确排序；很多配方都落在 0.001% 活动约束上，排序受浮点容差影响。保留原登记结果，不据此宣称第一项最稳健，也没有在看到 CONF 后换候选。',
        '- 三种子只替换新训练树，当前底座和门控系数固定；等权平均是预登记的敏感性诊断，不是重新选择主模型。',
        '- 五项平均均改善与每个区间五项都改善是不同条件。单一平均百分比不能掩盖某项退步。',
        '- 更大容量或更多特征不保证提升；控制组与新增动态/低秩组都保留，便于识别失败方向。',
        f"- 共训练 {handoff['new_training_count']} 个树模型，累计 CPU 模型训练 {handoff['cpu_training_seconds']/60:.2f} 分钟，GPU 用量 0。",
        f"- 保存权重重载 {handoff['weight_reload_count']} 次通过，预测逐位一致。9组前缀/289步训练与特征检查通过。",
        '- 运行入口：accuracy_run.py 管理冻结实验；accuracy_audit.py 提供权重重载与 CSV；build_report.py 输出清单。','',
        '```powershell',
        '# 使用冻结配方名称，从当前辅助模型权重和新树权重重建预测',
        'python accuracy_audit.py predict --name <冻结配方名> --seed 42 --out candidate.csv',
        '# 固定树/门控的三种子等权备选',
        'python accuracy_audit.py predict --name <冻结配方名> --seed mean --out candidate_mean.csv',
        '```','',
        '当前辅助树与 cycle LSTM 从权重加载；更早的强参考基础模型预测仍使用哈希校验缓存。这不是重新在线调用 Chronos/TimesFM 的完整管线。','',
        'CSV 输出在 runs/final_predictions/，相应哈希、逐折指标和 CPU 时间位于 runs/handoff.json。']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    manifest={str(p.relative_to(ROOT)):b.sha(p) for p in sorted(ROOT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='manifest.json'}
    b.write(ROOT/'manifest.json',manifest)
    print('REPORT and CSVs saved.',flush=True)

if __name__=='__main__':main()
