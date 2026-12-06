"""Write research documentation and manifest; never change frozen recipes."""
from pathlib import Path
import csv,sys
sys.dont_write_bytecode=True
import refine as g
def main():
    frozen=g.frozen();confirmation=g.read(g.ROOT/'runs/confirmation.json');audit=g.read(g.ROOT/'runs/independent_audit.json');assert audit['passed']
    dev=g.read(g.ROOT/'runs/development.json');rows=confirmation['candidates']
    with (g.ROOT/'runs/development_summary.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(['name','control','valid','eligible_for_freeze','target_mean_gain_percent','published_mean_gain_percent','target_metric_wins','target_fold_wins','worst_single_deterioration_percent','coefficients'])
        for r in dev['candidates']+dev['controls']:writer.writerow([r['name'],r['control'],r['valid'],r['eligible_for_freeze'],r['target']['mean_gain_percent'],r['published']['mean_gain_percent'],r['target']['metric_wins'],r['target']['fold_wins'],r['target']['worst_single_deterioration_percent'],str(r['coefficients'])])
    lines=['# Toto 预测区间门控复验（研究保留，不替换默认）','',
        '相对本轮最初目标基线，最佳冻结候选将五项相对误差均值降低 0.985365%，尚未达到 1%。两个候选相对最初目标均为五项平均指标改善；但相对已发布稳定版均仅 MAPE、M3 改善，MAE、RMSE、M6 退步。因此保留为准确率取舍研究，默认仍为已发布的 foundation_gate 方案。','',
        '全部六个历史窗口此前都已多次查看且存在重叠。本轮是在已知上一轮确认结果后登记的新探索，不是独立盲测。只用 DEV=[720,864,1008] 拟合和排序，冻结两候选后一次性计算 CONF=[576,1152,1439]；没有用本轮 CONF 重调权重、门控或分位数。','',
        '两个参考必须分清：target 为 accuracy_seed_next/runs/objective_blend/equal_average；published 为 foundation_gate_20261018/runs/final/load1000000_all_exclude_M6。以下数值均为百分比，正号代表误差下降。','',
        '| 候选 | target 平均下降 | target 改善项数 | target 改善区间 | target 最大单项退步 | published 平均下降 | published 改善项数 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        a,b=r['target']['all'],r['published']['all'];lines.append(f"| {r['name']} | {a['mean_gain_percent']:.9f} | {a['metric_wins']}/5 | {a['fold_wins']}/6 | {a['worst_single_deterioration_percent']:.9f} | {b['mean_gain_percent']:.9f} | {b['metric_wins']}/5 |")
    lines+=['','| 候选 / 参考 | MAE | RMSE | MAPE | M3 | M6 |','|---|---:|---:|---:|---:|---:|']
    for r in rows:
        for ref in ['target','published']:
            lines.append('| '+r['name']+' / '+ref+' | '+' | '.join(f"{r[ref]['all']['metric_gain_percent'][k]:+.9f}" for k in g.c.METRICS)+' |')
    lines+=['','| 起点 | uniform vs target | precision vs target | uniform vs published | precision vs published |','|---|---:|---:|---:|---:|']
    for o in g.c.ALL:
        values=[next(f['mean_gain_percent'] for f in r[ref]['all']['folds'] if f['origin']==o) for ref in ['target','published'] for r in rows]
        lines.append('| '+str(o)+' | '+' | '.join(f'{v:+.9f}' for v in values)+' |')
    lines+=['',
        '方法只增加预测时可见的区间宽度信息。b 是 target 预测，q 是 Toto raw_joint_c576 的中位预测，W=max(q90-q10,0)，d=(q-b)*b/(b+1000000)。固定流量阈值，未再次扫描阈值。',
        '',
        '- uniform：p=b*(1+cal)+w*d。',
        '- precision：r=(2*q+1)/(2*q+W+1)。',
        '- signal：r=abs(q-b)/(abs(q-b)+0.5*W+1)。',
        '- 两个条件门控：p=b*(1+cal)+(w1*r+w2*(1-r))*d。r 是不确定性代理，不能解释成已校准的概率。',
        '',
        '每个权重独立限制在 [0,0.6]，cal 在 [-0.01,0.01]。条件权重因为凸分区，不需要再限制 w1+w2。正则为 0.01*(((w1+w2)/2)^2+(w1-w2)^2+cal^2)；当两权重相同时，与 uniform 的 0.01*(w^2+cal^2) 完全一致，解析梯度已核对。',
        '',
        '登记 3 种结构 × 6 个指标保护集合 = 18 组，加 6 个匹配纯校准对照。保护集合为五指标全保护或五种四指标子集；逐折逐指标退步上限 2%。筛选与复验统一使用 1e-8 的比值容差，仅处理浮点误差，不放宽实质上限。DEV 必须至少四项实际均值改善、多数区间改善、均值下降，并比已发布方案的 DEV 综合误差更好。',
        '',
        '机制结论：signal 最佳结果退化成 w1=w2=0.6，与 uniform 相同，因此去重。precision 未超过 uniform 的整体误差收益，但相对 target 的六区间均改善。纯校准对照六组均选择零校准、没有收益。本轮没有证据证明预测区间门控在此数据上胜过匹配固定权重。完整失败和控制结果保留在 runs/development.json 与 development_summary.csv。',
        '',
        'uniform 系数为 [0.6, -0.005364786075673319]；precision 系数为 [0.4917232583660328, 0.6, -0.005899000179754758]。第一候选在起点 1008 的 RMSE 恰好触及 2% 约束，不应将这种边界结果描述为稳健裕量。',
        '',
        '论文仅作为有限设计依据：[Forecast combinations: an over 50-year review](https://arxiv.org/abs/2205.04216) 综述时变权重、非线性组合及其局限；[Bayesian forecast combination using time-varying features](https://arxiv.org/abs/2108.02082) 研究历史特征驱动的密度组合。这里实际实现的是少参数条件线性组合，不是 Bayesian 方法，也不声称复现论文或继承其效果。',
        '',
        '先看 runs/confirmation.json（双参考全部成绩）、runs/frozen.json（DEV冻结配方）、runs/independent_audit.json（重算证据）及 protocol.json（实验边界）。revisions 保存结果 JSON 类型修复之前的源码和协议；该修复仅将 NumPy 布尔量转为 Python 布尔量，发生在完整 DEV 筛选之前，未改变算法。',
        '',
        '在 competition 目录（本目录的上级）运行以下命令。只重放已冻结缓存，依赖 NumPy 2.4.1 和 Python 标准库，无需训练 CSV、torch、预训练权重或搜索缓存；不代表从原始历史重新运行全部基础模型。输出不存在时才写入：',
        '',
        '```powershell',
        'python fusion_refine_20261018/predict_frozen.py --origin 1728 --output uniform_candidate.csv',
        'python fusion_refine_20261018/predict_frozen.py --origin 1728 --candidate precision_exclude_RMSE --output precision_candidate.csv',
        '```','',
        '在 GitHub 根目录运行时，入口前增加 competition/。两个正式文件位于 runs/final/<候选名>/candidate_official.csv，289 行、timestamp 首列加 217 个小区，共 218 列，数值使用 %.10f。',
        '',
        'replay_manifest.json 绑定 baseline 七起点、Toto native 七起点、两个候选共十四个输出、Toto 元数据、配方与源码哈希。共 28 个 NPY，原有 baseline 和 Toto 可复用。逐项清单直接读取 manifest；不会依赖本机绝对路径。预测第 289 点使用原生第 289 输出，时间为起点加 288×5 分钟，不构造季节滞后或读取未来真值。',
        '',
        '验证覆盖：24 组 DEV 缓存独立指标重算；两个候选各七起点精确重建，最大浮点差为 0；双参考 DEV/CONF/六折指标与规范评分一致；正式 CSV 重建后字节完全一致；已有输出拒绝覆盖。未来隔离为门控接口与来源链检查，Toto 前缀突变测试复用已绑定上游记录，本轮不重复 GPU 推理。',
        '',
        '本轮没有新增随机训练或 GPU 推理，固定使用已登记 Toto 缓存；没有重新估计采样种子稳定性，不能宣称跨种子都获益。全流程研究依赖记录见 environment.json，复算入口为 audit_delivery.py。冻结保护会阻止在原目录重新搜索或覆盖确认；重做实验应使用另建目录和新协议。比赛未提交，默认候选未替换。','']
    (g.ROOT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    summary=dict(status='research_retained_default_unchanged',one_percent_target_met=False,published_default_changed=False,
        reason='Both frozen candidates improve all five metric means relative to original target, but only two relative to published gate; retain tradeoffs without default promotion.',
        candidates=[dict(name=r['name'],target_all={k:v for k,v in r['target']['all'].items() if k!='folds'},published_all={k:v for k,v in r['published']['all'].items() if k!='folds'},official_csv=r['official_csv']) for r in rows],
        protocol_sha256=g.c.sha(g.ROOT/'protocol.json'),frozen_sha256=g.c.sha(g.ROOT/'runs/frozen.json'),audit_sha256=g.c.sha(g.ROOT/'runs/independent_audit.json'),
        post_confirmation_exploration=True,independent_blind_validation=False,no_further_CONF_tuning=True)
    g.write(g.ROOT/'delivery_summary.json',summary)
    files={}
    for p in sorted(g.ROOT.rglob('*')):
        if not p.is_file() or p.name=='manifest.json' or any(x=='__pycache__' or x.startswith('.!!!') for x in p.parts):continue
        files[p.relative_to(g.ROOT).as_posix()]=dict(sha256=g.c.sha(p),bytes=p.stat().st_size)
    g.write(g.ROOT/'manifest.json',dict(files=files,post_confirmation_exploration=True,published_default_changed=False))
    print('DELIVERY',g.c.sha(g.ROOT/'manifest.json'),len(files),'files',flush=True)
if __name__=='__main__':main()
