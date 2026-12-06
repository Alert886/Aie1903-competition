"""Populate and execute the skill-scaffolded fixed-seed experiment notebook."""
from pathlib import Path
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parent;path=ROOT/'output/jupyter-notebook/seed-variance.ipynb'
nb=nbformat.read(path,as_version=4);M=nbformat.v4.new_markdown_cell;C=nbformat.v4.new_code_cell
nb.cells=[
 M('# 固定纯 LSTM 配方：三种子方差检验\n\n旧单种子开发结果之后独立登记。唯一候选为SAM .05 + 第50/60/…/600步权重平均，再对42/1903/2026三个种子的预测等权平均。旧空冻结不修改，种子42并非新增独立证据。'),
 C("from pathlib import Path\nimport json,numpy as np,pandas as pd\nroot=Path.cwd()\nif root.name!='lstm_flatness_seeds_20261018':\n    root=next(p for p in root.parents if p.name=='lstm_flatness_seeds_20261018')\nread=lambda n:json.loads((root/n).read_text())\nprotocol=read('protocol.json');rows=read('runs/all_dev_results.json');summary=read('runs/delivery_summary.json')\nprint(summary['decision'])\nprint('固定候选:',protocol['candidate']['id'],';新增训练次数:',protocol['new_training_jobs'])"),
 M('## 三种子候选与主要基准\n\n先在每个窗口和指标内除以同窗口基准误差，再跨窗口/指标平均。正数为误差下降。这是内部口径，不是官方综合分。四项均值、整体、多数窗口及2%护栏必须同时通过。'),
 C("def comparison_table(row):\n    return pd.DataFrame([dict(reference=name,gain_percent=x['mean_gain_percent'],better_metrics=x['improved_metrics'],winning_windows=x['winning_windows'],worst_regression_percent=x['worst_metric_regression_percent'],**x['mean_metric_gain_percent']) for name,x in row['comparisons'].items()])\ndisplay(comparison_table(rows[0]))\nprint('冻结:',summary['selected'])"),
 M('## 匹配控制与方差\n\n控制从同一随机初始化、同样本、同更新数开始，但普通AdamW只需要SAM一半的前反向次数。三种子预测平均不是将独立初始化的参数直接平均。单种子表仅解释波动，不能挑选最好种子或改变平均权重。'),
 C("seed_rows=[]\nfor row in rows:\n    for seed,refs in row['per_seed_diagnostics'].items():\n        x=refs['bestpure'];seed_rows.append(dict(role=row['role'],seed=seed,gain_percent=x['mean_gain_percent'],better_metrics=x['improved_metrics'],winning_windows=x['winning_windows']))\ndisplay(pd.DataFrame(seed_rows));display(comparison_table(rows[1]))"),
 M('## 固定窗口表现\n\n三个窗口重叠且历史已曝光；本图不构成统计显著性证据。'),
 C("import matplotlib.pyplot as plt\nfig,ax=plt.subplots(figsize=(8,4))\nfor row in rows:\n    ratio=np.array(row['comparisons']['bestpure']['ratios']);ax.plot(protocol['development'],100*(1-ratio.mean(1)),marker='o',label=row['role'])\nax.axhline(0,color='black',linewidth=.7);ax.set_xlabel('Forecast origin');ax.set_ylabel('Mean relative error improvement (%)');ax.legend();fig.tight_layout();plt.show()"),
 M('## 核验与成本\n\n全部旧seed42文件锁定SHA。新种子只有训练前缀，未来数据替换和固定权重重载要求同CUDA环境逐位一致。当前成本仅新增任务，旧seed42训练已在上一轮账本记过。'),
 C("checks=read('runs/audit_cuda.json');audit=read('runs/independent_metrics_audit.json')\nassert checks['count']==18 and audit['passed'] and audit['mean_arrays_rebuilt']==6\nprint('CUDA重载:',checks['count'],'最大差:',max(x['max_abs_reload_error'] for x in checks['checks']))\nprint('独立重算:',audit['comparison_count'],'组；新增GPU秒:',summary['gpu_incremental_seconds'])\nprint('CONF读取:',summary['CONF_read'])"),
 M('## 复现与停止\n\n`replay_mean.py`仅用NumPy重建已保存的DEV预测平均；`audit_results.py`独立重算五指标和冻结条件。冻结为空则停止，不读CONF、不导出正式CSV；非空也必须先等待主线程授权后续验证。协议和修订快照记录在本目录，旧目录保持只读。')]
nbformat.write(nb,path);NotebookClient(nb,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute();nbformat.write(nb,path)
print({'cells':len(nb.cells),'executed_code':sum(c.cell_type=='code' and c.execution_count is not None for c in nb.cells)})
