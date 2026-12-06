"""Render cached evidence only; this notebook never starts training or selection."""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
out = ROOT/'output/jupyter-notebook/generalization.ipynb'
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = [
md('''# 纯 LSTM：冻结早期表示能否减缓过拟合？

本Notebook只读取已经登记、冻结的实验结果，不训练、不选参、不读取CONF。
旧模型最初由比赛原始数据随机初始化；本轮从自己的同前缀100步检查点续训。
所有历史区间曾被研究且有重叠，不能称为盲测。'''),
code('''from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
root=Path.cwd()
if not (root/'protocol.json').exists():
    root=root.parents[1]
read=lambda name:json.loads((root/name).read_text(encoding='utf-8'))
protocol=read('protocol.json')
frozen=read('runs/frozen.json')
rows=read('runs/all_dev_results.json')
assert frozen['sources']==read('runs/registration.json')['sources']
print('DEV:',protocol['development'],'; configurations:',protocol['configurations'])
print('Additional steps:',protocol['additional_update_checkpoints'])'''),
md('''## 诊断依据

100→600步期间，训练损失下降但开发误差上升。下表误差变化为正表示退步。
编码表示漂移与误差同时出现，只是相关证据；本轮用匹配对照检查冻结参数是否有用。'''),
code('''diagnosis=read('runs/diagnosis_summary.json')
pd.DataFrame([{'recipe':x['name'],'train_loss_change_%':x['train_loss_change_percent'],
 'DEV_error_change_%':x['dev_error_change_percent'],
 'low_flow_MAPE_change_%':x['band_MAPE_change_percent']['low'],
 'encoder_change_%':x['encoder_change_percent']} for x in diagnosis])'''),
md('''## 单一干预与正确性

两种起点分别比较full/head/linear三个参数集合。损失、输入、学习率、批次表和每一步dropout随机流相同。
所有分支重新建立AdamW；full-reset是匹配控制，不把旧优化器轨迹当作相同。
冻结模块更新时仍维持train模式，因此没有额外关闭dropout。'''),
code('''checks=read('runs/cpu_verification.json')['checks']
pd.DataFrame([{'start':x['start'],'mode':x['mode'],
 'trainable_parameters':x['trainable_parameters'],
 'frozen_unchanged':x['all_frozen_bitwise_unchanged'],
 'prefix_safe':x['all_training_and_prediction_prefix_tensors_equal'],
 'reload_exact':x['fixed_weight_reload_exact']} for x in checks])'''),
md('''## 全部18个候选

正收益表示误差下降。相对pure9的收益和相对较弱的full-reset控制分开列出。
五指标按同折误差比平均；不是将不同量纲的原始指标直接相加。'''),
code('''table=pd.DataFrame([{'id':x['id'],'start':x['start'],'mode':x['mode'],
 'extra_steps':x['extra_step'],
 'gain_vs_pure9_%':x['vs_pure9']['mean_gain_percent'],
 'gain_vs_matched_full_%':x['vs_full_reset']['mean_gain_percent'],
 'gain_vs_initial100_%':x['vs_unchanged100']['mean_gain_percent'],
 'improved_mean_metrics':x['vs_pure9']['improved_metrics'],
 'winning_DEV_windows':x['vs_pure9']['winning_windows'],
 'worst_metric_regression_%':x['vs_pure9']['worst_metric_regression_percent']} for x in rows])
table.sort_values('gain_vs_pure9_%',ascending=False).reset_index(drop=True)'''),
code('''fig,axes=plt.subplots(1,2,figsize=(11,3.6),sharey=True)
for ax,start in zip(axes,protocol['starting_recipes']):
    for mode in ['full','head','linear']:
        a=table[(table.start==start)&(table['mode']==mode)].sort_values('extra_steps')
        ax.plot(a.extra_steps,a['gain_vs_pure9_%'],marker='o',label=mode)
    ax.axhline(0,color='black',linewidth=.8)
    ax.set_title(start)
    ax.set_xlabel('Additional updates after forecast step 100')
    ax.grid(alpha=.2)
axes[0].set_ylabel('Mean relative error reduction vs pure9 (%)')
axes[1].legend()
fig.tight_layout()
plt.show()'''),
md('''## 冻结结果和停止规则

候选必须相对pure9至少4项均值改善、整体下降、至少2/3开发窗改善且任一折指标退步不超过2%。
5项改善优先；不合格就空冻结，不为了寻找好结果继续CONF。'''),
code('''print('Frozen candidates:',[x['id'] for x in frozen['candidates']])
if not frozen['candidates']:
    print('Empty freeze: stop at DEV. No new CONF or full-data candidate was produced.')
best=min(rows,key=lambda x:x['vs_pure9']['mean_ratio'])
print('Lowest DEV mean error:',best['id'])
pd.DataFrame({'metric_gain_vs_pure9_%':best['vs_pure9']['mean_metric_gain_percent']})'''),
code('''audit=read('runs/audit_cuda.json')
budget=read('runs/budget.json')
print('Reloaded checkpoints:',audit['prediction_count'])
print('Largest exact CUDA reload error:',max(x['max_abs_reload_error'] for x in audit['checks']))
print('Independently recomputed metric rows:',len(audit['recomputed_metric_rows']))
print('Charged GPU-stage seconds:',budget['charged_seconds'])
print('Charged GPU-stage hours:',budget['charged_seconds']/3600)
for name,expected in read('runs/registration.json')['sources'].items():
    actual=hashlib.sha256((root.parent/name).read_bytes()).hexdigest()
    assert actual==expected,name
print('Registered source hashes verified.')'''),
md('''## 解释边界

冻结表示若仅超过全量续训、仍落后pure9，就支持“少更新能缓解部分过拟合”，不能称最佳纯模型升级。
这组实验没有改变训练目标，无法解决所有流量区间的目标冲突。
固定权重重载一致也不等于跨设备重新训练逐位一致。

动机参考：[Kumar et al., ICLR 2022](https://arxiv.org/abs/2202.10054)。视觉任务结论仅提供假设，本实验没有使用论文中的外部权重或数据。''')]
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}})
out.parent.mkdir(parents=True,exist_ok=True)
nbf.write(nb,out)
NotebookClient(nb,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
assert all(c.execution_count is not None and not any(o.output_type=='error' for o in c.outputs)
           for c in nb.cells if c.cell_type=='code')
nbf.write(nb,out)
print(out)
