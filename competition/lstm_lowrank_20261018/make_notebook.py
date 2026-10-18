"""Populate and execute the skill-scaffolded spatial-regularization notebook."""
from pathlib import Path
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parent;path=ROOT/'output/jupyter-notebook/spatial-regularization.ipynb'
nb=nbformat.read(path,as_version=4);M=nbformat.v4.new_markdown_cell;C=nbformat.v4.new_code_cell
nb.cells=[
M('# 过去空间子空间正则：纯 LSTM 的有限检验\n\n检验历史共同变化是否能约束过拟合。模型仍输出217个小区的完整预测；PCA只用于训练损失，不硬投影预测。全部权重随机初始化，不用外部模型权重或预测。'),
C("from pathlib import Path\nimport json,numpy as np,pandas as pd\nroot=Path.cwd()\nif root.name!='lstm_lowrank_20261018':\n    root=next(p for p in root.parents if p.name=='lstm_lowrank_20261018')\nread=lambda n:json.loads((root/n).read_text())\np=read('protocol.json');rows=read('runs/all_dev_results.json');s=read('runs/delivery_summary.json')\nprint(s['decision']);print('训练:',s['new_training_jobs'],'检查点:',s['checkpoints'],'候选:',s['eligible_candidates'])"),
M('## 因果边界和公式\n\n每个训练样本从自身截止时刻前288点计算log空间标准化矩阵，取右奇异向量的前8列 $U$。预测位置修正 $R$ 按同一历史窗口标准差缩放，惩罚 $R_\\perp=R-U(U^T R)$ 的能量。正交损失按209维归一化，普通收缩按217维归一化；两者使用相同的可见标签掩码和覆盖权重。第289步季节基线也只读取截止时刻之前的数据。'),
C("checks=read('runs/cpu_checks.json');print('检查batch:',checks['actual_check_batch_shape'],'正式每步窗口数:',checks['registered_train_windows'])\nassert checks['zero_regularizer_exact_old_training_two_steps'] and checks['same_next_dropout_rng'] and checks['own_window_PCA_future_free'] and checks['step289_past_only']\nprint('前缀、梯度、零正则匹配和CPU重载通过')"),
M('## 固定矩阵和主比较\n\n5种训练配置×3种子×3开发窗口；只检查100/600步。只允许4个正交候选的三种子等权预测平均入选。控制仅用于归因。主比较为已有75/25纯模型组合，pure9为次比较；两者不能混称。正数表示误差下降。'),
C("def table(reference):\n    return pd.DataFrame([dict(id=r['id'],control=r['diagnostic_only'],gain_percent=r['comparisons'][reference]['mean_gain_percent'],metrics=r['comparisons'][reference]['improved_metrics'],windows=r['comparisons'][reference]['winning_windows'],worst_regression_percent=r['comparisons'][reference]['worst_metric_regression_percent']) for r in rows])\ndisplay(table('bestpure'));print('冻结:',s['selected'])"),
M('## 匹配控制的归因\n\n相同种子、初始化、dropout、训练窗口和更新数。优于普通训练只说明正则可能有效，不等于超过最佳纯模型。全部单种子也记录，不能在结果后挑种子或窗口。'),
C("display(table('matched_no_regularizer'));display(table('matched_isotropic'))\nloss=pd.DataFrame(s['loss_history'])\ndisplay(loss.groupby(['config','step'])[['original_loss','regularization','weighted_regularization']].mean())"),
M('## 窗口表现\n\n这些开发窗口重叠且历史已曝光。下图仅描述方向，不能据此宣称显著性或盲测泛化。'),
C("import matplotlib.pyplot as plt\nfig,ax=plt.subplots(figsize=(9,4))\nfor r in rows:\n    if not r['diagnostic_only']:\n        x=np.array(r['comparisons']['bestpure']['ratios']);ax.plot(p['development'],100*(1-x.mean(1)),marker='o',label=r['id'].replace('_three_seed_mean',''))\nax.axhline(0,color='black',linewidth=.7);ax.set_xlabel('Forecast origin');ax.set_ylabel('Relative error improvement (%)');ax.legend(fontsize=8);fig.tight_layout();plt.show()"),
M('## 重载、独立重算与复现\n\n`runner.py audit`对90份固定权重核对同CUDA环境逐位重载和未来替换。`audit_results.py`不导入训练实现，独立重建30份三种子平均并重算五指标。`replay_mean.py`仅需NumPy重放DEV缓存；`prepare_reproduction.py`另建不含训练结果的输入镜像。'),
C("audit=read('runs/independent_metrics_audit.json');cuda=read('runs/audit_cuda.json')\nassert audit['passed'] and audit['mean_arrays_rebuilt']==30 and cuda['count']==90\nprint('独立比较:',audit['comparison_count'],'权重:',audit['weight_hashes_verified'])\nprint('CUDA最大差:',s['cuda_reload_max_abs_error'],'新增GPU秒:',s['gpu_incremental_seconds'])\nprint('读取CONF:',s['CONF_read'],'生成正式CSV:',s['official_csv_created'])"),
M('## 结论边界\n\n以冻结记录为准。空冻结就停止，不能把相对较弱控制的收益称作升级；非空也必须按同一配方完成后续确认。没有根据结果继续扩rank、正则强度或训练步数。经典PCA与子空间约束属于已知思想，此处只是对自建LSTM的实验适配。')]
nbformat.write(nb,path);NotebookClient(nb,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute();nbformat.write(nb,path)
print({'cells':len(nb.cells),'executed_code':sum(c.cell_type=='code' and c.execution_count is not None for c in nb.cells)})
