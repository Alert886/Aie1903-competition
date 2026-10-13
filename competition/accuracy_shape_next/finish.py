"""Summarize this complete round without changing frozen recipes or old defaults."""
from pathlib import Path
import shape as s
b=s.b;ROOT=s.ROOT;PARENT=s.PARENT

def main():
    assert b.read(ROOT/'preconfirmation_audit.json')['audit_source_sha256']==b.sha(ROOT/'audit.py')
    assert b.read(ROOT/'preconfirmation_secondary.json')['source_sha256']==b.sha(ROOT/'timestamp_audit.py')
    result=b.read(ROOT/'runs/independent_audit.json');decision=b.read(ROOT/'runs/retention_decision.json');secondary=b.read(ROOT/'runs/timestamp_audit.json')
    chosen=decision['candidate']
    decision_label={'five':'五项均值全改善，保留新候选','four':'四项均值改善的备用候选','keep_previous':'保留上一轮候选'}[decision['preferred']]
    rows=result['results'];lines=['# 新五指标基准后的继续优化','',
        '本轮固定比较上一轮已保留的 `asinh_c288_q35_mean`；更旧的 quantile15 累计改善单列。它们都是历史回测，不能称为隐藏测试准确率。',
        '',f"按确认前写定的保留规则：**{decision_label}**。",'']
    if chosen:
        c=chosen['current'];lines.extend([f"新增候选：`{chosen['name']}`。相对上一轮候选平均相对误差下降 **{c['mean_gain_percent']:.6f}%**，五项均值中 **{c['mean_metric_wins']}/5** 改善，**{c['improved_origins']}/6** 区间平均改善。最大单项退步 **{c['worst_single_deterioration_percent']:.6f}%**。",
            f"[候选CSV](../{chosen['csv']['path']})。SHA256：`{chosen['csv']['sha256']}`。",''])
    else:lines+=['本轮没有满足五项或四项备用规则的新候选，继续保留上一轮文件；没有把失败实验换个基准描述为提升。','']
    lines+=['| 冻结候选 | 对上一轮改善 | 对更旧q15累计改善 | 均值改善项数 | 改善区间 | 最大单项退步 |', '|---|---:|---:|---:|---:|---:|']
    for row in rows:
        c=row['current'];lines.append(f"| {row['name']} | {c['mean_gain_percent']:+.6f}% | {row['q15']['mean_gain_percent']:+.6f}% | {c['mean_metric_wins']}/5 | {c['improved_origins']}/6 | {c['worst_single_deterioration_percent']:.6f}% |")
    lines+=['','正数代表误差下降。五项为MAE、RMSE、MAPE、真实值≥30万/≥100万的MAPE（M3/M6）；先逐区间求相对误差，再对区间与指标等权平均，不是官方综合分或准确率百分点。','',
        '| 冻结候选 | MAE | RMSE | MAPE | M3 | M6 |','|---|---:|---:|---:|---:|---:|']
    for row in rows:lines.append('| '+row['name']+' | '+' | '.join(f'{v:+.6f}%' for v in row['current']['metric_gain_percent'].values())+' |')
    lines+=['','## 实际尝试','',
        '- 纯LSTM：三个既有自建主干×八种原始/中流量加权/非对称/平滑相对损失/分组平衡与偏差约束，共24结构设置、96检查点。所有权重随机初始化，未来真实流量档位不进入推理。开发冻结后补三种子与匹配control归因，结果见 `../lstm_midband_next/`。',
        '- 融合：36种配方，以七类固定专家、预测负载与已知前中后跨度分组，对比平均误差与最小指标收益目标，包含完全匹配的纯校准对照。预冻结的两个候选都是joint9最大最小目标，其开发均值收益约0.3700%/0.3037%，对应校准对照约0.0295%/0.0208%。确认结论必须看上表，不能直接用开发提升代替。',
        '- 曲线修正：32个登记设置（中值raw/log有单调等价项，因此不是32个独立机制）。较宽的Gaussian/median没有获得有效权重，DCT只在最高预测负载档得到少量非零权重。开发最优平均收益约0.0284%，其中校准对照已贡献约0.0149%；这种小差异不能夸大。',
        '- 联合：18组预登记的小型有界组合；按各路线独立开发冻结的顺序最多取两个候选，先联合冻结，才读取各路线这轮的确认分数。',
        '', '## 重叠时间与预测跨度检查','',
        '六折1734个预测时间行覆盖1152个唯一真实时刻。同一真实时刻，最早起点规则偏向较长跨度（零基平均180.5步），最近起点规则偏向较短跨度（107.5步）。下面使用每个真实时间一次的聚合指标，是不同计分口径的辅助检查，不改变正式留用规则，不是置信区间。',
        '', '| 候选 | 时间选择规则 | 平均改善 | 改善指标数 |','|---|---|---:|---:|']
    for row in secondary['results']:
        if row['name'].startswith('pure_'):continue
        lines.append(f"| {row['name']} | {row['rule']} | {row['mean_gain_percent']:+.6f}% | {row['improved_metrics']}/5 |")
    seeds=b.read(ROOT/'runs/seed_audit.json')
    lines+=['','## 固定联合权重的随机种子检查','',
        '保持融合分支、曲线分支及全部系数不变，只将纯LSTM专家换成另两个随机种子或三个种子的等权均值。该诊断在联合确认之前登记，不用于挑选种子或重新拟合，正式主候选仍采用冻结的seed42。',
        '', '| 联合候选 | 纯LSTM种子 | 平均改善 | 均值改善项数 | 改善区间 | 最大单项退步 |',
        '|---|---|---:|---:|---:|---:|']
    for row in seeds['results']:
        c=row['all_six']['current']
        lines.append(f"| {row['name']} | {row['seed']} | {c['mean_gain_percent']:+.6f}% | {c['mean_metric_wins']}/5 | {c['improved_origins']}/6 | {c['worst_single_deterioration_percent']:.6f}% |")
    lines+=['',
        '主候选换成seed2026时，MAPE均值退步约0.0438%，因此不能声称五项全胜对每个种子都成立。三个单种子都保持平均改善；固定等权种子平均也五项改善。',
        '另外，all_g5_mean的三个种子等权版本在诊断中平均改善约0.4181%，五项均值改善。所有非主种子变体（包括失败变体）均保存在 `runs/exploratory_seed_variants/`，没有根据这些确认结果挑选种子或覆盖预登记主方案。这些是下一轮可以复核的探索结果，不是新增盲测证据。']
    matched=b.read(PARENT/'lstm_midband_next/runs/matched_controls.json')['results']
    pair=next(r for r in matched if r['member']=='ensemble' and r['seed']=='equal_average')
    gains={k:100*(1-v) for k,v in pair['metric_mean_ratios'].items()}
    lines+=['','## 为什么纯LSTM没有整体升级','',
        f"同主干、同种子、相同步数的原损失对照显示，新损失的三种子组合平均误差下降 {100*(1-pair['mean_ratio']):.6f}%；逐指标改善为 "+'、'.join(f'{k} {v:+.4f}%' for k,v in gains.items())+'。',
        '这支持收益来自目标之间的取舍：更重视相对误差和中等流量后，MAPE/M3改善，但大误差更敏感的RMSE退步。与上一轮已经选好的纯LSTM九网络组合相比，新纯组合平均反而略差约0.0371%，不足以替换原纯模型；与本轮asinh融合基准仍有约5.0332%的平均误差差距。',
        '融合中只给它有界的局部权重，保留其互补部分，因此单独较弱的模型仍可能改善组合。历史结果支持这一解释，不能据此断言隐藏测试也有相同收益。']
    lines+=['','## 复现边界与检查','',
        '纯LSTM同配置同种子重新训练的轨迹不保证逐位一致：控制实验已发现长训练会放大小数值差异。因此另外登记了同头、同种子、相同步数的control复训，专门区分损失改变和训练波动。固定已保存权重的推理重载、源代码/数据/预测哈希与前缀检查是另一回事，不能混称“训练完全确定”。',
        '本轮所有历史窗口已反复曝光且部分重叠，系数使用DEV标签学习，输入特征仅访问可见历史。即使先冻结再确认，也不是全新时间盲测；小幅收益仍需官方隐藏测试验证。最终CSV只验证289行、217目标列、正确时间戳与列序、有限非负，公开数据没有最终预测期标签。',
        '根节点用独立NumPy公式重算五指标；静态审阅确认门控不使用未来真值、前缀扰动不改变特征、时间去重映射正确。源码维护修复（导入和链式哈希检查）在输入绑定前完成，旧快照保留在 `prebinding_snapshots`。',
        '', '## 文件与运行','',
        '- `runs/independent_audit.csv`：所有候选直接对新/旧两个基准的复算。',
        '- `runs/retention_decision.json`：按预先规则得出的留用候选。',
        '- `runs/timestamp_audit.json`：唯一时间戳口径诊断。',
        '- `runs/seed_audit.json`：固定联合权重下的纯LSTM种子替换诊断。',
        '- `runs/exploratory_seed_variants.json`：全部非主种子变体和CSV，探索留存，不改变本轮选择。',
        '- `output/jupyter-notebook/shape-review.ipynb`：已执行教学分析。',
        '- `../fusion_margin_next/README.md` 与 `../lstm_midband_next/README.md`：两路模型各自的复现与失败记录。',
        '', '```bash','python audit.py --manifest audit_packet.json','python timestamp_audit.py','python finish.py','python build_notebook.py','```','',
        '以上命令只复算冻结结果；训练、系数组合和候选CSV保留原文件。比赛未自动提交，旧默认未覆盖。','']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    previous=b.read(PARENT/'accuracy_joint_next/runs/aggregate_budget.json')['cumulative_hours_with_allowances']
    pure=b.read(PARENT/'lstm_midband_next/runs/budget.json')['charged_seconds']
    b.write(ROOT/'runs/aggregate_budget.json',{'previous_hours':previous,'new_pure_gpu_stage_seconds':pure,
        'additional_check_allowance_seconds':60,'cumulative_hours_with_allowance':previous+(pure+60)/3600,
        'note':'GPU-stage wall-time ledger, not utilization integral; pure matched-control diagnostic included in its ledger. Fusion/shape/joint are CPU only.'})
    print('REPORT_COMPLETE',chosen['name'] if chosen else 'keep_previous')

if __name__=='__main__':main()
