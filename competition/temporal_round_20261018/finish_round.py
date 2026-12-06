"""Write the round decision from frozen results; no model fitting or selection changes."""
from pathlib import Path
import numpy as np
import confirm_joint as c
j=c.j;R=j.R;P=j.P;e=j.e;t=j.t

def main():
    c.release();assert j.read(R/'joint_final_audit.json')['passed']
    confirmation=j.read(R/'joint_confirmation.json');joint=j.read(R/'joint_development.json')
    shape=j.read(P/'distribution_shape_20261018/development.json')
    pure=j.read(P/'lstm_lowrank_20261018/runs/all_dev_results.json')
    pure_frozen=j.read(P/'lstm_lowrank_20261018/runs/frozen.json')
    temporal=j.read(t.ROOT/'runs/development.json')
    chosen=next((r for r in confirmation['rows'] if r['qualifies_upgrade']),None)
    current={o:e.load_ref(e.G,o) for o in e.ALL}
    stable=c.independent_report(current,e.ALL,e.B)
    effective={o:np.load(P/chosen['files'][str(o)]['path'],allow_pickle=False) for o in e.ALL} if chosen else current
    target=c.independent_report(effective,e.ALL,e.B)
    ref=P/'lstm_scratch/runs/main/reference';manifest=j.read(ref/'manifest.json');data=t.c.Data()
    assert manifest['data']==data.fingerprint
    oldratios=[]
    for o in e.ALL:
        path=ref/f'fusion_{o}.npy';assert j.sha(path)==manifest['files'][path.name]
        y=data.values[o:o+289];old=np.load(path,allow_pickle=False)
        oldratios.append(e.metrics(y,effective[o])/e.metrics(y,old))
    oldratios=np.stack(oldratios)
    bestpure=min([r for r in pure if not r['diagnostic_only']],key=lambda r:r['comparisons']['bestpure']['mean_ratio'])
    summary=dict(status='completed_with_upgrade' if chosen else 'completed_no_upgrade',
        fixed_target=e.B.relative_to(P).as_posix(),prior_stable=e.G.relative_to(P).as_posix(),
        one_percent_met=bool(chosen and chosen['one_percent_met']),default_changed=bool(chosen),
        recommended_candidate=chosen['name'] if chosen else 'load1000000_all_exclude_M6',
        retained_upgrade=chosen['name'] if chosen else None,retained_pure=[r['id'] for r in pure_frozen['candidates']],
        stable_vs_target=stable,effective_vs_target=target,
        effective_vs_earliest=dict(mean_gain_percent=float(100*(1-oldratios.mean())),
            metric_gain_percent=dict(zip(e.KEYS,(100*(1-oldratios.mean(0))).tolist())),ratios=oldratios.tolist()),
        counts=dict(distribution_fits=len(shape['rows']),temporal_fits=len(temporal['candidates'])+len(temporal['controls']),
            joint_fits=len(joint['rows']),pure_training_runs=45,pure_checkpoints=90,pure_selectable_candidates=4),
        best_pure_development=bestpure,confirmation=confirmation['rows'],
        acceptance='Atleast4metricmeans improve,overallmeanlower,majoritywindowsbetter,worstfoldmetricregression<=2% with ratio tolerance1e-8 against BOTH priorstableandfixedtarget. Fivepreferred.',
        exploratory_historical=True,independent_blind_test=False,official_submission=False,
        global_frozen_sha256=j.sha(R/'global_frozen.json'),publication_verification='Separate GitHub release receipt; computation record alone does not confirm publication')
    j.write(R/'round_summary.json',summary)
    table='\n'.join('| '+r['name']+' | '+f"{r['published']['development']['mean_gain_percent']:.6f}% | {r['published']['all']['mean_gain_percent']:.6f}% | {r['published']['all']['metric_wins']}/5 | {r['published']['all']['fold_wins']}/6 | {r['published']['all']['worst_single_deterioration_percent']:.6f}% | "+('保留' if r['qualifies_upgrade'] else '不保留')+' |' for r in confirmation['rows'])
    pv=bestpure['comparisons']['bestpure'];mc=bestpure['comparisons']['matched_no_regularizer'];iso=bestpure['comparisons']['matched_isotropic']
    decision=('联合候选通过四项及以上改善门槛，保留为新版本：`'+chosen['name']+'`。' if chosen else '本轮没有通过六区间验收的新融合版本，继续使用原稳定版。')
    report=f'''# 时间聚合、分布修正与LSTM空间正则 · 2026-10-18

{decision} 当前保留方案相对固定目标平均误差下降 **{target['mean_gain_percent']:.6f}%**；直接对齐最早Chronos/TimesFM/时刻修正方案，下降 **{summary['effective_vs_earliest']['mean_gain_percent']:.6f}%**。这些是六个已曝光历史区间的探索回测，不能代表官方隐藏测试或班级名次。

## 本轮做了什么

1. 诊断开发区间中15/30/60分钟块均值误差占比；约半小时74%的平方误差可由块均值偏差解释。未来真值辅助的oracle仅用于诊断，未成为训练输入、候选或收益承诺。
2. 已有固定Toto1B权重直接预测聚合历史，6种粗尺度/变换加严格原频率fullprefix对照，21份开发预测；另与旧raw576对照做54次有限融合拟合，原分支没有合格候选。
3. 六种过去经验分布/IQR幅度修正做42次单方向拟合，没有至少四项改善的合格方案。
4. 在未阅读新Toto成绩前另登记54次联合拟合，比较均值目标与最弱受保护指标目标；冻结两组五项改善配方后，才评估其余三个历史区间。
5. 纯LSTM独立完成45次随机初始化训练、90个100/600步检查点：rank8空间正交惩罚、同强度各向同性与零正则控制，固定三种子。没有外部权重或外部预测进入纯模型训练/筛选。

## 两个冻结融合候选

表中收益均相对进入本轮时的稳定版；正数表示误差减少。是否保留还同时检查固定目标基准。

| 候选 | 开发平均改善 | 六区间平均改善 | 平均指标改善数 | 改善区间 | 单折单项最大退步 | 决定 |
|---|---:|---:|---:|---:|---:|---|
{table}

开发结果与六区间结果的差异必须如实保留，不能看完其余区间后修改权重或挑选个别小区。冻结记录为`global_frozen.json`，所有原生预测、系数和失败结果都保存。

## 纯LSTM结果

四个可选三种子候选中，开发平均最佳为`{bestpure['id']}`，相对当前最佳纯方案平均改善 **{pv['mean_gain_percent']:.6f}%**，改善{pv['improved_metrics']}/5项、{pv['winning_windows']}/3区间。相对同训练步数零正则控制改善{mc['mean_gain_percent']:.6f}%，相对同强度各向同性控制改善{iso['mean_gain_percent']:.6f}%。负数表示更差；不能用胜过较弱控制替代胜过当前最佳方案。

纯分支保留候选：{summary['retained_pure']}。详细训练与对照见`../lstm_lowrank_20261018/README.md`。

## 为什么多模型并不自动提升

Toto的半小时方向在零融合权重附近有四项较好的局部梯度，但会损害MAPE，单独加入时总体无收益。历史分布映射可能补偿这种幅度偏差，因而值得联合验证；它也可能放大不可预测噪声。更大历史解释率、更多模型和更高显存占用都不是准确率提升的证据。

## 队友先看与复现

- 先看本文件和`round_summary.json`，再运行`output/jupyter-notebook/temporal-round-analysis.ipynb`理解误差分解、对照、四项门槛和最终决定。
- `joint.py`保存预登记的54次有限开发搜索；`confirm_joint.py`重建已冻结预测；`audit_final.py`核对CSV、指标、来源和保留规则。
- `../foundation_temporal_20261018/`是Toto原生输入/推理与失败记录，`../distribution_shape_20261018/`是CPU幅度修正，`../lstm_lowrank_20261018/`是纯训练路线。
- 结果写入命令默认拒绝覆盖旧证据。在独立副本运行，并按仓库的`download_artifacts.py`恢复研究所需历史缓存；默认latest仍只用于当前保留预测。GPU训练依赖与版本见各分支记录。

```powershell
python temporal_round_20261018/audit_final.py --check
```

上述`--check`命令只读重算并与`joint_final_audit.json`核对，可反复执行。Notebook也不修改冻结记录。首次审核写入和完整训练命令应在独立实验副本中运行。

没有自动比赛提交。GitHub更新通过独立发布回执核验；本地计算总结不等同于已发布完成。
'''
    path=R/'README.md';assert not path.exists();path.write_text(report,encoding='utf8')
    print('ROUND_COMPLETE',summary['status'],target['mean_gain_percent'],summary['one_percent_met'])

if __name__=='__main__':main()
