"""Fill the skill-scaffolded notebook, then execute the cached evidence on CPU."""
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parent
path=ROOT/'output/jupyter-notebook/mixup.ipynb'
nb=nbformat.read(path,as_version=4)
M=nbformat.v4.new_markdown_cell;C=nbformat.v4.new_code_cell
nb.cells=[
 M('# 同时间原始轨迹混合增强：纯 LSTM 对照\n\n仅比赛原始数据、随机初始化。问题是：相似小区的凸组合，是否能缓解短历史、滑窗高度重叠造成的过拟合？本 Notebook 只复核冻结开发结果，不训练、不选择确认区间。'),
 C("from pathlib import Path\nimport json,sys,numpy as np,pandas as pd\nroot=Path.cwd()\nif root.name!='lstm_mixup_20261018':\n    root=next(p for p in [*root.parents,root] if (p/'protocol.json').exists() and p.name=='lstm_mixup_20261018')\nsys.path.insert(0,str(root))\nimport mixup as m\nm.validate()\nrows=json.loads((root/'runs/all_dev_results.json').read_text())\nfrozen=json.loads((root/'runs/frozen.json').read_text())\nprint('开发候选:',len(rows),'冻结候选:',[r['id'] for r in frozen['candidates']])"),
 M('## 设计与因果边界\n\n同一绝对时间的两个小区使用相同 λ 混合输入、标签和身份嵌入：`x̃_i(t)=λx_i(t)+(1−λ)x_j(t)`，另一行采用对称混合，保持每时刻全网总流量。先在原始尺度混合，再重算 log1p、标准化与历史季节特征。邻居和归一化只拟合该折预测起点前的数据；每个训练滑窗的季节信息只到自身截止点。已知未来时钟允许，未来流量禁止。\n\n三种预测头 × 四种增强 × 固定 100/300/1000 更新，共 36 个开发候选。无增强对照与增强模型有相同初始化、采样、dropout 随机流和更新预算。不是外部预训练，也不是精确复现 C-Mixup。'),
 C("protocol=json.loads((root/'protocol.json').read_text())\nprint('DEV:',protocol['development'],'checkpoints:',protocol['fixed_checkpoints'])\nprint(protocol['selection'])\nprint('sources:',m.stamp())"),
 M('## 与当前最佳纯模型比较\n\n正值表示平均相对误差下降。每个指标先除以同窗口基准误差，再等权平均；不能把此表理解成官方单一综合分。当前最佳纯模型是先前 75/25 组合，pure9 是更早九网络组合。单个增强网络与这些组合不同，匹配单网络对照另表报告。'),
 C("def table(reference):\n    return pd.DataFrame([dict(id=r['id'],gain_pct=r['comparisons'][reference]['mean_gain_percent'],improved=r['comparisons'][reference]['improved_metrics'],wins=r['comparisons'][reference]['winning_windows'],worst_pct=r['comparisons'][reference]['worst_metric_regression_percent'],**r['comparisons'][reference]['mean_metric_gain_percent']) for r in rows]).sort_values('gain_pct',ascending=False)\npd.set_option('display.max_rows',40)\ndisplay(table('bestpure'))"),
 M('## 匹配训练预算控制\n\n这里与同一预测头、同一检查点的 none 比。即使增强优于该控制，仍须通过最佳纯方案门槛才能升级。'),
 C("display(table('matched_none'))\ndisplay(table('pure9').head(6))\ndisplay(table('published_hybrid').head(6))"),
 M('## 训练目标下降是否换来验证改善\n\n训练 loss 仅在同一个预测头内部比较，数值不能跨头直接排名。验证曲线没有读取确认区间。'),
 C("import matplotlib.pyplot as plt\nfig,axes=plt.subplots(1,3,figsize=(14,4))\nfor ax,head in zip(axes,['point','mq','normal']):\n    for recipe in m.RECIPES:\n        rr=sorted([r for r in rows if r['config']['head']==head and r['config']['recipe']==recipe],key=lambda r:r['steps'])\n        ax.plot([r['steps'] for r in rr],[r['comparisons']['bestpure']['mean_gain_percent'] for r in rr],marker='o',label=recipe)\n    ax.axhline(0,color='black',linewidth=.7);ax.set_title(head);ax.set_xlabel('updates');ax.set_ylabel('DEV gain vs bestpure (%)')\naxes[0].legend();fig.tight_layout();plt.show()"),
 M('## 正确性、成本与停止条件\n\n108 个权重独立重载；改动预测起点后流量，预测必须不变。若冻结为空，按事先协议停止，不生成确认成绩或正式候选 CSV。所有历史窗口已曝光且重叠，不能称盲测。'),
 C("audit=json.loads((root/'runs/audit_cuda.json').read_text())\nbudget=json.loads((root/'runs/budget.json').read_text())\nassert len(rows)==36 and audit['prediction_count']==108\nassert audit['eligible_count']==len(frozen['ranking'])\nprint('重载:',audit['prediction_count'],'最大差:',max(x['max_abs_reload_error'] for x in audit['checks']))\nprint('复算比较:',len(audit['canonical_comparisons']),'GPU阶段秒:',budget['charged_seconds'])\nprint('冻结:',frozen['ranking'])"),
 M('## 复现依赖\n\n权重回放用 `replay.py`；完整训练使用 `mixup.py prepare/screen` 与 `evaluate.py select`，详见 README。大体积 CPU panel 张量可以从原始数据重建，不包含在交付包；原始配对、哈希和全部模型权重保留。参考论文和实际采用/未采用的部分已写入 protocol.json。')]
nbformat.write(nb,path)
NotebookClient(nb,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
nbformat.write(nb,path)
print({'cells':len(nb.cells),'executed_code':sum(c.cell_type=='code' and c.execution_count is not None for c in nb.cells),'path':str(path)})
