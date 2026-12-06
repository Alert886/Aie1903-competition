"""Generate concise Chinese delivery guide from audited results, never model selection."""
import core as c
ROOT=c.ROOT
p=c.read(ROOT/'delivery_selection.json');selected=next((x for x in p['candidates'] if x['name']==p['selected']),None)
lines=['# 本轮优化：形状分解、状态门控、多种子','',
       '这是一次历史回测优化。旧默认和旧候选没有覆盖，比赛没有自动提交。','',
       '## 先看什么','',
       '- `delivery_comparison.csv`：最终候选对上一轮固定方案的五指标对比。',
       '- `delivery_selection.json`：最终选择、输入哈希、逐区间与重叠诊断。',
       '- `audit_packet.json`：原冻结阶段的独立重算结果，原样保留。',
       '- `output/jupyter-notebook/seed-regime-review.ipynb`：已执行的教学分析。',
       '- `../lstm_shapelevel_next/`：只用本题数据的从零 LSTM、权重与训练记录。',
       '- `../fusion_regime_next/`：历史状态门控融合与匹配校准对照。','',
       '## 本轮结果','']
if selected:
    r=selected['all_six'];cum=p['selected_vs_initial_aligned']
    lines += [f"保留候选：`{selected['name']}`。相对上轮 `accuracy_shape_next/runs/joint_final/all_g5_weakest`，五指标相对误差平均下降 **{r['mean_gain_percent']:.6f}%**，{r['mean_metric_wins']}/5 项均值改善，{r['improved_origins']}/6 个区间平均改善。",
              f"单区间单指标最大退步 {r['worst_single_deterioration_percent']:.6f}%。对最早按同起点复现的 Chronos-2＋TimesFM＋时刻修正方案，累计下降 **{cum['mean_gain_percent']:.6f}%**；直接重算，未叠加各轮百分比。",'',
              '|指标|对上一轮误差下降|','|---|---:|']
    lines += [f"|{k}|{v:.6f}%|" for k,v in r['metric_gain_percent'].items()]
    lines += ['',f"CSV：`../{selected['csv']['path']}`",f"CSV SHA256：`{selected['csv']['sha256']}`",'',
              f"将重复时刻总权重设为1的诊断改善为 {selected['diagnostics']['overlap_weighted_mean_gain_percent']:.6f}%；逐小区 MAE 改善 {selected['diagnostics']['cell_MAE_wins']}/217。",'']
else:lines+=['本轮没有通过预登记保留标准的新候选，继续保留旧方案。','']
lines += ['## 尝试内容与失败对照','',
          '18 个纯 LSTM 配置 × 4 个训练步数检查点；48 个状态门控配置；28 个种子/权重策略；24 个联合配置。开发区间为720/864/1008，复核为576/1152/1439，每条路线最多冻结两个结构。最后额外补测1个固定等权平均。',
          '**最后追加的等权平均是在看到复核结果后提出的探索实验。** 原冻结阶段没有五项均值都改善的方案。两种冻结目标的 MAPE/M3 表现互补，因此仅测试一次50/50平均，没有搜索权重。虽然它通过历史保留规则，仍不能称为独立验证；完整边界见 objective_blend_protocol.json。',
          'LSTM 将日内形状与近期水平分离，比较对数分支、原始尺度分支及门控，三种子为42/1903/2026。外部预测仅用于独立评估和最终混合，未进入纯模型训练。',
          '多种子共同约束、两折权重平均不是自动更优。完整结果在 `runs/screen.json`；两折子拟合满足约束不代表平均系数在全部DEV仍满足，已逐项记录在 `runs/constraint_diagnostics.json`。冻结选择没有因此事后改写。','']
for r in p['pure_results']:
    if r['seed']=='equal_average':
        q=r['vs_old_pure'];lines.append(f"- 纯模型 `{r['name']}` 三种子均值，相对原最佳纯 LSTM 误差下降 {q['mean_gain_percent']:.6f}%（负值表示变差），{q['mean_metric_wins']}/5 均值改善，{q['improved_origins']}/6 区间改善。")
lines += ['', '## 怎么运行','',
          '以下从 `数据竞赛` 目录执行；依赖版本见各目录 environment.json。既有数据与前几轮缓存必须一起保留。','',
          '```bash',
          'python accuracy_seed_next/predict_frozen.py --origin 1728 --output accuracy_seed_next/output/new_prediction.csv',
          'python accuracy_seed_next/verify.py',
          'python accuracy_seed_next/package.py verify',
          '```','',
          '预测入口从 SHA 校验过的专家预测缓存，按冻结权重重建最终预测，支持登记的七个起点；不声称可直接接受任意新数据。输出路径必须不存在，避免覆盖。',
          '纯模型训练与预测按 `lstm_shapelevel_next/README.md` 操作。不要在已有实验目录直接重跑全部搜索：冻结文件故意禁止覆盖。要做下一轮，请建立新实验目录并登记协议。','',
          '## 结论边界','',
          '五项相对误差等权平均是内部选型口径，不是官方综合分。六个区间有重叠且已经多轮调参；最后一次等权平均还是复核后探索。隐藏测试和班级排行榜未验证，不保证名次。',
          '论文仅提供分解、状态归一化和组合估计的思路，没有把标准模块称为原创算法。重跑训练可能有GPU数值漂移；固定权重重载和预测一致性另行校验。','']
(ROOT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
print('REPORT_WRITTEN')
