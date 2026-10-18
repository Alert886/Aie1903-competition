"""Fill the skill-scaffolded teaching notebook; execution is a separate verified step."""
from pathlib import Path
import nbformat as n
R=Path(__file__).resolve().parent
path=R/'output/jupyter-notebook/temporal-round-analysis.ipynb'
nb=n.read(path,as_version=4)
md=n.v4.new_markdown_cell;code=n.v4.new_code_cell
nb.cells=[
md('''# 时间聚合、分布修正与空间正则

面向课程同学：理解本轮假设、对照和实际筛选结果。无需GPU；运行只读取已保存结果，不重新调参、训练或提交比赛。依赖Python、NumPy、pandas、Matplotlib、nbformat；完整模型环境见各分支记录。

验收口径：至少四项**平均指标**改善、总体平均相对误差下降、过半历史区间改善，并保留单折单项退步不超过2%的约束。五项全部改善优先。改善基准同时包括固定目标与当前稳定版。

这些历史区间已多次查看且部分重叠，后续三个区间在本轮只用于冻结后评估，但不属于独立盲测。'''),
code('''from pathlib import Path
import json, hashlib, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

possible = [Path.cwd(), *Path.cwd().parents]
P = next(candidate for root in possible for candidate in [root, root/'competition']
         if (candidate/'temporal_round_20261018/joint_protocol.json').is_file())
R = P/'temporal_round_20261018'
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
print('Python', sys.version.split()[0], 'NumPy', np.__version__, 'pandas', pd.__version__)
print('数据根目录:', P.name)'''),
md('''## 1. 先区分可解释误差与可达到的收益

把一个半小时区块内的误差写成“区块平均误差＋围绕均值的波动”，两者平方和恰好分解总平方误差。区块均值占比高，只能说明这里有误差可解释，不能证明模型能预测出正确均值。

诊断文件还包含用未来真实均值修正的oracle示例；它使用真值，不能作为模型、参选预测、预期收益或正式上界。下表仅展示误差分解。'''),
code('''diagnostic = read(R/'diagnostics_development.json')
table = pd.DataFrame([{'minutes': 5*int(k),
    'block_mean_error_energy_%': 100*v['mean_block_error_energy_fraction']}
    for k,v in diagnostic['summary'].items()])
table.round(3)'''),
md('''## 2. 三条机制各有一个需要验证的假设

- Toto聚合：先把历史聚合为15、30、60分钟均值，再预测区块均值；保留稳定方案的区块内形状，并限制修正幅度。另有原始频率fullprefix对照，避免把更长历史带来的收益错归因于聚合。
- 历史分布：保留预测值的大小次序，按过去流量分布修正幅度；对照为线性IQR缩放。观测包含噪声，强行匹配分布可能让点预测更差。
- 纯LSTM空间正则：从每个训练样本之前的288条历史得到rank8空间基底，对预测修正中偏离共享方向的部分加惩罚。完整217维输出保留，并配无正则和同强度各向同性惩罚对照。

单方向分布试验失败后，另登记联合试验，比较平均误差目标与“优先改善最弱的受保护指标”目标。此扩展发生在阅读新Toto成绩前，但已知道分布单方向失败，因此属于自适应探索。'''),
code('''shape = read(P/'distribution_shape_20261018/development.json')['rows']
temporal = read(P/'foundation_temporal_20261018/runs/development.json')
pure = read(P/'lstm_lowrank_20261018/runs/all_dev_results.json')
summary = pd.DataFrame([
    {'branch': 'distribution_single', 'development_rows': len(shape),
     'eligible': sum(r['eligible'] for r in shape)},
    {'branch': 'Toto_temporal_single', 'development_rows': len(temporal['candidates'])+len(temporal['controls']),
     'eligible': sum(r['eligible_for_freeze'] for r in temporal['candidates'])},
    {'branch': 'pure_LSTM_regularizer', 'development_rows': len(pure),
     'eligible': len(read(P/'lstm_lowrank_20261018/runs/frozen.json')['candidates'])},
    {'branch': 'joint_shapes', 'development_rows': len(read(R/'joint_development.json')['rows']),
     'eligible': sum(r['eligible'] for r in read(R/'joint_development.json')['rows'])}
])
summary'''),
md('''## 3. 开发集上的五项改善，是否延续到其余区间？

下表列的是冻结的两组联合候选。`development`用于选型；`confirmation`是本轮冻结后读取的另外三个已曝光历史区间；`all`合并六个区间。正数表示误差降低。不能在看过后两列后重新选择权重。'''),
code('''confirmation = read(R/'joint_confirmation.json')
rows = []
for item in confirmation['rows']:
    for stage in ['development','confirmation','all']:
        result = item['published'][stage]
        rows.append({'candidate': item['name'], 'stage': stage,
            'gain_%': result['mean_gain_percent'], 'metric_wins': result['metric_wins'],
            'window_wins': result['fold_wins'],
            'worst_regression_%': result['worst_single_deterioration_percent'],
            'eligible': result['eligible']})
pd.DataFrame(rows).round(6)'''),
code('''keys = ['MAE','RMSE','MAPE','M3','M6']
fig, axes = plt.subplots(1, len(confirmation['rows']), figsize=(11,3.3), sharey=True)
for ax,item in zip(np.atleast_1d(axes), confirmation['rows']):
    gains = [item['published']['all']['metric_gain_percent'][key] for key in keys]
    ax.bar(keys, gains, color=['#167d8d' if value>0 else '#b85748' for value in gains])
    ax.axhline(0,color='#444444',linewidth=.8)
    ax.set_title(item['recipe']['group']+' / all 6 windows')
    ax.set_ylabel('Error reduction vs stable (%)')
fig.tight_layout()
plt.show()
print('保留的新联合候选:', confirmation['retained'])'''),
md('''## 4. 读对筛选口径

练习：假设五项相对误差是`[0.98, 0.99, 0.97, 1.01, 0.995]`，其中1代表与基准一样。它有几项改善？平均改善多少？是否仅凭这五个均值就能认定满足本项目全部要求？先写下判断，再运行答案单元。'''),
code('''ratios = np.array([0.98, 0.99, 0.97, 1.01, 0.995])
wins = int((ratios < 1-1e-8).sum())
gain = 100*(1-ratios.mean())
assert wins == 4 and np.isclose(gain, 1.1)
print('答案:', wins, '项改善，平均误差下降', round(gain, 3), '%。')
print('还要检查各区间胜率、每折每项最大退步，并对两个指定基准分别计算。')'''),
md('''## 5. 核对结果没有悄悄改动

哈希可以验证文件一致性；它不能消除反复试验造成的选择偏差。下面只核对冻结边界与算术审核，不启动GPU。'''),
code('''global_frozen = read(R/'global_frozen.json')
for name,digest in global_frozen['files'].items():
    assert sha(P/name) == digest, name
assert global_frozen['joint_frozen_sha256'] == sha(R/'joint_frozen.json')
assert read(R/'joint_development_audit.json')['passed']
assert read(R/'joint_final_audit.json')['passed']
assert read(P/'distribution_shape_20261018/audit_result.json')['passed']
print('冻结绑定及开发/确认算术核对通过。最终交付判断见 round_summary.json。')
round_summary = read(R/'round_summary.json')
print('本轮状态:', round_summary['status'])
print('达到固定目标1%:', round_summary['one_percent_met'])'''),
md('''## 参考与下一步思考

[Temporal Hierarchies](https://fpp.robjhyndman.com/publications/temporal-hierarchies/)支持研究不同聚合频率的互补性；[聚合预测的理论反例](https://arxiv.org/abs/2407.02367)说明聚合并不天然更好。[Deep Factors](https://proceedings.mlr.press/v97/wang19k.html)与[DeepGLO](https://github.com/rajatsen91/deepglo)提供共享和局部分工的思路，本轮并非其完整复现。

讨论题：为什么历史rank8能解释约75%的水平波动，却不能据此断言“未来误差能降低75%”？提示：区分历史解释率、未来可预测变化，以及训练目标与最终评分。答案要点是：过去的主要变化方向不必覆盖未来跨日变化，噪声不可预测，且五种评分惩罚不同。''')]
nb.metadata.kernelspec=dict(display_name='Python 3',language='python',name='python3')
n.write(nb,path)
print(path)
