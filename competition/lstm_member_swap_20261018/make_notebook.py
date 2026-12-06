"""Populate and execute the skill-scaffolded CPU member replacement notebook."""
from pathlib import Path
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parent;path=ROOT/'output/jupyter-notebook/member-replacement.ipynb'
nb=nbformat.read(path,as_version=4);M=nbformat.v4.new_markdown_cell;C=nbformat.v4.new_code_cell
nb.cells=[
M('# 纯LSTM组合：成员替换与配对差分\n\n旧组合的normal家族占52.5%，其余家族占47.5%。本轮保留后者，检验新的正交正则模型能否在组合内部贡献收益。全部预测来自纯数据、随机初始化LSTM；本轮不训练网络。'),
C("from pathlib import Path\nimport json,numpy as np,pandas as pd\nroot=Path.cwd()\nif root.name!='lstm_member_swap_20261018':\n    root=next(p for p in root.parents if p.name=='lstm_member_swap_20261018')\nread=lambda n:json.loads((root/n).read_text(encoding='utf-8'))\np=read('protocol.json');rows=read('runs/all_dev_results.json');s=read('runs/delivery_summary.json')\nprint(s['decision']);print('候选:',s['candidate_count'],'诊断:',s['diagnostic_rows'],'GPU秒:',s['GPU_seconds'])"),
M('## 成员来源与严格配对\n\nB=0.075P+0.15Q+0.525N+0.25S，各家族为三种子均值，共12网络。旧N与新C虽配方和100步预算一致，但采样/dropout轨迹不同。只有新R/C/I的初始权重、采样及缓存逐组匹配。R=正交0.3，C=无正则，I=各向同性0.3。'),
C("e=read('research/member_lineage.json')\ndisplay(pd.DataFrame(e['lineage_checks']))\nprint('严格配对组:',len(e['strict_new_matched_controls']),'旧N与新C随机流匹配:',e['old_vs_new_random_stream_match'])"),
M('## 两个问题、六个候选\n\nA=B+0.525α(R−N)，只换normal槽位。D=max(0,B+0.525α(R−C))，迁移严格配对的正则差分；D含负C系数，不能称凸集成。固定α为0.25/0.5/1，未按结果增加网格。正数表示误差下降。'),
C("def table(reference,controls=False):\n    return pd.DataFrame([dict(id=r['id'],gain_percent=r['comparisons'][reference]['mean_gain_percent'],metrics=r['comparisons'][reference]['improved_metrics'],windows=r['comparisons'][reference]['winning_windows'],worst_regression_percent=r['comparisons'][reference]['worst_metric_regression_percent'],eligible=r['eligible']) for r in rows if r['diagnostic_only']==controls])\ndisplay(table('bestpure'));print('冻结:',s['selected'])"),
M('## 归因控制\n\nA还要比同α的A_C整体和多数窗口更好，避免把重新训练带来的改变全算成正则收益。A_I和D_I只用于诊断，不可入选。相对弱控制的收益不代表超过B。'),
C("display(table('matched_no_regularizer'));display(table('bestpure',controls=True))\nprint('实际裁剪点数:',s['clipped_points_total'])"),
M('## 为什么微小均值改善仍不合格\n\nD_R_a1p0改善MAE、RMSE、M6，但MAPE和M3退步；三个窗口只有一个综合改善。要求至少四项均值、整体、多数窗口和2%护栏同时通过。'),
C("import matplotlib.pyplot as plt\nr=next(x for x in rows if x['id']=='D_R_a1p0');v=r['comparisons']['bestpure']\nfig,axes=plt.subplots(1,2,figsize=(10,3.5))\naxes[0].bar(list(v['mean_metric_gain_percent']),list(v['mean_metric_gain_percent'].values()));axes[0].axhline(0,color='black',linewidth=.7);axes[0].set_ylabel('Relative error improvement (%)')\naxes[1].bar([str(o) for o in p['development']],100*(1-np.array(v['ratios']).mean(1)));axes[1].axhline(0,color='black',linewidth=.7);axes[1].set_xlabel('Forecast origin');fig.tight_layout();plt.show()"),
M('## 复核、未来边界与停止\n\n新CPU检查证明缓存公式忽略未来标签和其他小区的污染输入，并拒绝非DEV起点；它不是重新训练模型的前缀检验。27个组成权重的CUDA前缀检查来自已冻结上一轮。`audit.py`独立复算72组指标和48个输出，不导入训练或选择实现。'),
C("a=read('runs/independent_audit.json');c=read('runs/cpu_checks.json')\nassert a['passed'] and a['comparisons']==72 and a['exact_prediction_replays']==48 and c['passed']\nprint('继承前缀检查:',len(c['inherited_matched_CUDA_prefix_checkpoints']))\nprint('CPU评分秒:',s['CPU_selection_seconds'],'CONF读取:',s['CONF_read'],'正式CSV:',s['official_csv_created'])"),
M('## 复现与结论\n\n`predict_frozen.py`只用NumPy和本目录replay_inputs可重放失败候选的DEV数组；输出不能用于说明已通过确认。`README.md`列出完整审计依赖。空冻结停止，不读取CONF，不新增GPU训练。开发窗口重叠、历史已曝光，且本轮在已知单成员成绩后登记，不能宣称独立盲测或统计显著。')]
nbformat.write(nb,path);NotebookClient(nb,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute();nbformat.write(nb,path)
print({'cells':len(nb.cells),'executed_code':sum(c.cell_type=='code' and c.execution_count is not None for c in nb.cells)})
