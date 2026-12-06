"""Fill the skill-scaffolded notebook, then execute it without training."""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parent
path=ROOT/'output/jupyter-notebook/progress.ipynb'
nb=nbf.read(path,as_version=4)
md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
nb.cells=[
md('# 本轮优化：精度、取舍与推理时间\n\n比较基准为本轮开始时的 quantile15 融合。正百分数表示误差下降。优先五项指标均值同时改善，并要求多数历史区间改善。本笔记本只读结果与预测文件，不重新训练。'),
code('''from pathlib import Path
import sys, json, numpy as np, pandas as pd
np.random.seed(42)
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'audit.py').exists())
sys.path.insert(0, str(root))
import audit
read = lambda p: json.loads(p.read_text(encoding='utf-8'))
names = audit.METRICS
print('DEV:', audit.DEV, '全部历史起点:', audit.ORIGINS)
print('数据哈希:', audit.Data().fingerprint['train_sha256'])'''),
md('## 先登记、后检查\n\n本轮分别登记24种融合、24种在线误差修正、10个纯LSTM结构×4检查点；收到纯模型开发冻结后，再按预登记的8种桥接配置搜索。各路线只在开发起点选择参数，随后固定检查其余起点。所有历史窗口都已反复曝光且有重叠，这不是独立盲测。'),
code('''table = pd.read_csv(root/'runs/independent_audit.csv')
cols = ['candidate','mean_gain_percent','improved_fold_count','improved_mean_metric_count',*names]
display(table.loc[table.reference.eq('current'), cols].round(6))'''),
md('## 独立复算一个完整候选\n\n对每个起点先计算五指标相对当前方案的误差比，再跨起点和指标等权平均。M3/M6按真实流量阈值筛选，分组融合则只根据可见预测分组。不要把阈值样本数当第六、第七项误差。'),
code('''candidate = 'three_tree_cycle_5_p0.0'
paths = {o:root.parent/f'fusion_mean_next/runs/{"development" if o in audit.DEV else "confirmation"}/{candidate}/{o}.npy' for o in audit.ORIGINS}
recomputed = audit.evaluate(paths)
saved = read(root/'runs/independent_audit.json')['results'][candidate]
assert recomputed == saved
display(pd.DataFrame({k:recomputed[k]['metric_gains_percent'] for k in ['current','strong']}).round(6))
display(pd.Series(recomputed['current']['fold_gains_percent'],name='各区间平均改善%').to_frame())'''),
md('## 纯 LSTM 单独评价\n\n平滑输出头在开发区间比更复杂的分段输出更好，但确认结果收益集中最早区间。均值小幅下降不等于稳定胜出；完整损失、步数与失败配置见纯模型Notebook。'),
code('''pure = read(root.parent/'lstm_pure_refine/runs/summary.json')
display(pd.DataFrame(pure['seed_results'])[['seed','gain_vs_old_single_percent','gain_vs_old_three_percent','gap_to_current_quantile15_percent','improved_folds']].round(5))'''),
md('## 相同硬件、相同推理范围\n\n以下是5090上的20次同步CUDA测量，基础模型预测缓存已加载；包含历史特征、树和LSTM计算与融合，不包含Chronos/TimesFM重新推理。首次编译成本单列。纯LSTM仅网络前向的亚毫秒计时不可直接加入本表。'),
code('''timing = read(root/'runs/bundle_benchmark_cuda_compiled.json')
r = timing['records'][0]
display(pd.DataFrame([{ '版本':k, '中位数ms':r[k]['median_seconds']*1000,'P95ms':r[k]['p95_seconds']*1000 } for k in ['current_previous','current_shared','new_mean']]).round(3))
print('首次加载/编译及正确性检查合计秒:', round(r['cold_with_verification_seconds'],3))
v = read(root/'runs/bundle_verify_cuda_compiled.json')
drift = [abs(x) for row in v['records'] if 'numerical_metric_relative_difference' in row for m in row['numerical_metric_relative_difference'].values() for x in m.values()]
print('七起点CUDA检查通过；最大指标相对数值偏差:', max(drift))'''),
md('## 结论与复现入口\n\n保留当前均衡方案，并提供编译加速。高平均收益候选比当前再降约0.435%，但MAE/RMSE/M3均值退步，因此单独保留。三种子等权纯模型桥接改善0.138%，四项均值改善，MAPE退0.172%，5/6区间改善，可按用户四项退而求其次的偏好保留。MAE/M3余量很小，且这是预登记种子敏感性结果，不是开发阶段重新选择的主模型，也不宣称五项全面升级。在线误差修正未满足多数区间要求。\n\n运行 `python audit.py` 可重建六折表。`python fast_bundle.py predict --device cuda --compiled --candidate current --out result.csv` 保留当前配方；将candidate改为mean得到高平均收益候选。输出文件必须尚不存在，比赛提交不会自动执行。')
]
nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'}
nbf.write(nb,path)
NotebookClient(nb,timeout=120,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
nbf.write(nb,path)
assert all(c.get('execution_count') is not None for c in nb.cells if c.cell_type=='code')
print('Executed',sum(c.cell_type=='code' for c in nb.cells),'code cells:',path)
