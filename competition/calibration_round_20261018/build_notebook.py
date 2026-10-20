"""Fill the skill-scaffolded explanatory notebook; execute after round completion."""
from pathlib import Path
import nbformat as n
R=Path(__file__).resolve().parent
path=R/'output/jupyter-notebook/calibration-round-analysis.ipynb'
nb=n.read(path,as_version=4);md=n.v4.new_markdown_cell;code=n.v4.new_code_cell
nb.cells=[
md('''# 负载分组修正与原时钟平滑对照

目标是在当前已保留方案上继续降低误差，至少四项平均指标改善、总体下降、多数区间改善；第五项允许小幅退步，五项改善优先。

这是反复曝光、相互重叠的六个历史区间上的探索，不是盲测。下面只读取固定记录，不训练模型、不拟合权重、不提交比赛。'''),
code('''from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
cwd=Path.cwd().resolve()
choices=[cwd,*cwd.parents]
P=next(q for b in choices for q in [b,b/'competition',b/'数据竞赛'] if (q/'calibration_round_20261018/protocol.json').is_file())
R=P/'calibration_round_20261018'
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
summary=read(R/'round_summary.json')
print('结论:',summary['status'])
print('默认:',summary['default_folder'])
print('相对固定目标改善%:',summary['default_vs_target']['mean_gain_percent'])'''),
md('''## 1. 为什么不能只把修正加大？

上一轮分布修正保留预测的时间次序、借过去流量分布修正幅度。固定公式再用一次未必更好，因为 MAPE 更重视低流量相对误差，而 M3/M6 只统计真实流量达到阈值的部分。'''),
code('''continuation=read(P/'calibration_continuation_20261018/development.json')['rows']
pd.DataFrame([{'total_applications':r['total_steps'],**r['current']['metric_gain_percent'],
              'mean_gain_%':r['current']['mean_gain_percent'],'eligible':r['eligible']} for r in continuation])'''),
md('''## 2. 分开控制修正幅度，但不能偷看真值

设当前预测为 g，平滑阈值函数 s(t)=g⁴/(g⁴+t⁴)。三个权重为 1−s(30万)、s(30万)−s(100万)、s(100万)，它们非负且和为1。权重仅依赖已知预测；正式 M3/M6 评分仍按真实值分组，二者不能混淆。

有两个对照：统一幅度的同一映射、只有负载分组缩放。单看平均分更好也不够，仍需四项和多数区间要求。'''),
code('''g=np.array([50000.,300000.,600000.,1000000.,3000000.])
s=lambda t:1/(1+(t/g)**4)
w=np.column_stack([1-s(300000),s(300000)-s(1000000),s(1000000)])
assert (w>=0).all() and np.allclose(w.sum(1),1)
pd.DataFrame(w,index=g,columns=['low_weight','middle_weight','high_weight']).round(4)'''),
code('''shape=read(P/'calibration_loadshape_20261018/development.json')['rows']
pd.DataFrame([{'name':r['name'],'gain_%':r['current']['mean_gain_percent'],
              'metric_wins':r['current']['metric_wins'],'window_wins':r['current']['fold_wins'],
              'eligible':r['eligible']} for r in shape]).sort_values(['eligible','gain_%'],ascending=False).head(12)'''),
md('''## 3. 两个独立模型方向

Toto 分支对可见输入作因果滑动平均，但仍保留每个5分钟时间点；同长度原始输入是控制组。它预测平滑后的序列，再相对同样平滑的现有预测作有界修正，未进行不稳定的反卷积。

纯 LSTM 分支固定其他成员，只替换 normal 成员或迁移新正则与严格匹配零正则的差分。旧 normal 与新零正则的采样和 dropout 流不同，直接替换不能单独证明正则有效。六个候选均未通过，因此纯模型保持不变。'''),
code('''pd.DataFrame(summary['branch_summary'])'''),
md('''## 4. 冻结配方后的结果

下表以本轮前的当前版本作为参照。排序在看另外三个历史区间前固定；不能事后按确认分数挑选权重。正数表示误差下降。'''),
code('''rows=[]
for r in summary['evaluated_candidates']:
    for stage in ['development','confirmation','all']:
        x=r['current'][stage]
        rows.append({'candidate':r['name'],'stage':stage,'gain_%':x['mean_gain_percent'],
                     'metric_wins':x['metric_wins'],'window_wins':x['fold_wins'],'eligible':x['eligible']})
pd.DataFrame(rows).round(6)'''),
md('''## 5. 练习与复核

假设五项均值比为 [0.99,0.995,0.98,0.999,1.001]，是否自动满足本项目所有标准？先判断，再执行答案。'''),
code('''ratios=np.array([.99,.995,.98,.999,1.001])
assert (ratios<1-1e-8).sum()==4
print('四项改善，平均误差下降',round(100*(1-ratios.mean()),3),'%。')
print('但仍缺每个区间结果；须检查多数区间与单项最大退步，以及两个基准。')
f=read(R/'global_frozen.json')
for name,h in f['files'].items():assert sha(P/name)==h,name
assert read(P/'calibration_loadshape_20261018/final_audit.json')['passed']
print('冻结文件与最终审计通过。达到固定目标1%:',summary['one_percent_met'])'''),
md('''## 阅读与反思

[点预测校准论文](https://arxiv.org/abs/2108.03210)说明校准与预测的统计目标有关；历史分布匹配本身不能证明条件校准。[Toto官方仓库](https://github.com/DataDog/toto)提供实际推理实现，本轮使用固定权重版本。

讨论：某个单模型误差下降，为什么换进融合后可能变差？答案要点：融合收益还取决于它和其他成员的误差相关性、混合权重以及各指标的惩罚方式。''')]
nb.metadata.kernelspec=dict(display_name='Python 3',language='python',name='python3')
n.write(nb,path);print(path)
