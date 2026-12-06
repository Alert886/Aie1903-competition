"""Populate the skill-scaffolded notebook and execute cached evidence on CPU."""
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parent;path=ROOT/'output/jupyter-notebook/flatness.ipynb'
nb=nbformat.read(path,as_version=4);M=nbformat.v4.new_markdown_cell;C=nbformat.v4.new_code_cell
nb.cells=[
 M('# 纯 LSTM：SAM 与固定权重轨迹平均\n\n只使用比赛原始数据、随机初始化。检验优化器/权重平均能否缓解短历史过拟合，保持网络与损失不变。所有表是 DEV 三窗证据；不是隐藏测试。'),
 C("from pathlib import Path\nimport json,sys,numpy as np,pandas as pd\nroot=Path.cwd()\nif root.name!='lstm_flatness_20261018':\n    root=next(p for p in root.parents if p.name=='lstm_flatness_20261018')\nsys.path.insert(0,str(root))\nimport flatness as f\nf.validate()\nrows=json.loads((root/'runs/all_dev_results.json').read_text())\nfrozen=json.loads((root/'runs/frozen.json').read_text())\nprint('选型候选:',sum(not r['diagnostic_only'] for r in rows),'控制:',sum(r['diagnostic_only'] for r in rows))\nprint('冻结:',[r['id'] for r in frozen['candidates']])"),
 M('## 机制及固定矩阵\n\nSAM 先沿当前梯度方向扰动参数，再用扰动位置的梯度更新原参数：`e=ρg/(||g||₂+1e−12)`。两次前反向使用同一批、同一 dropout；第一梯度不裁剪，精确恢复参数后，第二梯度裁剪到 1 再做 AdamW。它检验对小幅参数扰动是否更稳健，并不自动证明泛化改善。\n\n两种头 × AdamW/SAM.02/SAM.05 × raw/EMA.98/等权平均 × 100/600 步，共 36 候选。EMA 从第50步开始；等权平均采样50、60、…步。均为同一训练轨迹的参数平均，不是跨随机初始化直接混权重。无循环学习率，不能声称复现原论文SGD配方。'),
 C("p=json.loads((root/'protocol.json').read_text())\nprint(p['selection'])\nprint('EMA:',p['ema'])\nprint('SWA-style:',p['swa'])"),
 M('## 主要参考：已有最佳纯组合\n\n正数是误差下降。每项先相对同窗口基准取误差比，再跨指标和窗口等权平均；不是官方综合分。4个AdamW双更新控制被明确排除出选型。'),
 C("def table(reference,diagnostics=False):\n    return pd.DataFrame([dict(id=r['id'],gain_pct=r['comparisons'][reference]['mean_gain_percent'],improved=r['comparisons'][reference]['improved_metrics'],wins=r['comparisons'][reference]['winning_windows'],worst_pct=r['comparisons'][reference]['worst_metric_regression_percent'],**r['comparisons'][reference]['mean_metric_gain_percent']) for r in rows if r['diagnostic_only']==diagnostics]).sort_values('gain_pct',ascending=False)\npd.set_option('display.max_rows',40)\ndisplay(table('bestpure'))"),
 M('## 两类控制与权重平均归因\n\n同更新数AdamW是主要训练对照。AdamW2x只在与SAM比较时具有相同前反向次数：SAM每宏步一次参数更新，AdamW2x两次更新。平均权重与同一轨迹raw比较，用于区分平均和扰动各自的收益。'),
 C("display(table('matched_same_updates').head(12))\ndisplay(table('same_trajectory_raw').head(12))\ndisplay(table('bestpure',diagnostics=True))\nsam=[r for r in rows if r['config']['optimizer_kind'].startswith('sam')]\ndisplay(pd.DataFrame([{'id':r['id'],'gain_vs_2x_adam_pct':r['comparisons']['adamw_two_pass_diagnostic']['mean_gain_percent']} for r in sam]).sort_values('gain_vs_2x_adam_pct',ascending=False).head(8))"),
 M('## 固定步数与读出的曲线\n\n100和600均事先固定，不在确认结果之后加检查点。'),
 C("import matplotlib.pyplot as plt\nfig,axes=plt.subplots(2,3,figsize=(13,7))\nfor i,head in enumerate(['normal','mq']):\n    for j,readout in enumerate(f.READOUTS):\n        ax=axes[i,j]\n        for method in ['adamw','sam002','sam005']:\n            rr=sorted([r for r in rows if r['config']['head']==head and r['config']['optimizer_kind']==method and r['readout']==readout],key=lambda r:r['steps'])\n            ax.plot([r['steps'] for r in rr],[r['comparisons']['bestpure']['mean_gain_percent'] for r in rr],marker='o',label=method)\n        ax.axhline(0,color='black',linewidth=.6);ax.set_title(head+' / '+readout);ax.set_xlabel('updates');ax.set_ylabel('gain vs bestpure (%)')\naxes[0,0].legend();fig.tight_layout();plt.show()"),
 M('## 独立参照和正确性\n\n保留pure9及发布混合方案对照，不能把对较弱训练控制的提升冒充对最佳方案的升级。权重重载与修改未来数据检查在同CUDA环境要求逐位一致；CPU与CUDA可以有内核数值差。'),
 C("display(table('pure9').head(4));display(table('published_hybrid').head(4))\naudit=json.loads((root/'runs/audit_cuda.json').read_text())\nbudget=json.loads((root/'runs/budget.json').read_text())\nassert audit['prediction_count']==120 and len(audit['canonical_comparisons'])==240\nassert audit['eligible_count']==len(frozen['ranking'])\nprint('重载:',audit['prediction_count'],'最大差:',max(x['max_abs_reload_error'] for x in audit['checks']))\nprint('GPU阶段秒:',budget['charged_seconds'])"),
 M('## 停止规则与复现\n\n无合格冻结则止于DEV，不读CONF、不追加种子或正式CSV。历史窗口已曝光且重叠，不是三个独立样本。研究动机及官方源文件哈希见proposal.md、protocol.json、runs/research_record.json；回放入口replay.py，完整重跑入口prepare_reproduction.py。')]
nbformat.write(nb,path)
NotebookClient(nb,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
nbformat.write(nb,path)
print({'cells':len(nb.cells),'executed_code':sum(c.cell_type=='code' and c.execution_count is not None for c in nb.cells)})
