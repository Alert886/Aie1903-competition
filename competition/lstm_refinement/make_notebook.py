from pathlib import Path
import json
import nbformat as nbf
ROOT=Path(__file__).resolve().parent
path=ROOT/'output/jupyter-notebook/refinement-results.ipynb'
path.parent.mkdir(parents=True,exist_ok=True)
nb=nbf.read(path,as_version=4) if path.exists() else nbf.v4.new_notebook()
m=nbf.v4.new_markdown_cell; c=nbf.v4.new_code_cell
nb.cells=[
m("# LSTM 第二轮定向优化\n\n目标：在上一轮从零训练 LSTM 的基础上，改善样本利用和峰值误差。此轮开始前，最终历史检验已经公开；以下历史成绩只能称为重复回测，不能重新解释成盲测。"),
c("from pathlib import Path\nimport json\nimport numpy as np\nimport pandas as pd\nfrom IPython.display import display, Image\nROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'research/model.py').exists())\nREPORTS = ROOT / 'runs/main/reports'\ndef read(path):\n    return json.loads(Path(path).read_text(encoding='utf-8'))\nresult = read(REPORTS / 'result.json')\nnp.random.seed(42)\nprint('已使用历史检验：', result['history_is_exposed'], '；比赛已提交：', result['submitted'])"),
m("## 先看与原方案的差距\n\nMAE、RMSE 是流量单位；MAPE、M3、M6 是百分数。下表的误差变化是相对变化，不是百分点变化。内部五项误差比值的平均数不是官方综合分。"),
c("display(pd.read_csv(REPORTS / 'repeated_historical_comparison.csv').round(4))\ndisplay(pd.read_csv(REPORTS / 'error_changes.csv').round(2))\ndisplay(Image(filename=str(REPORTS / 'error_changes.png')))"),
m("## 假设与训练边界\n\n旧方案只使用完整 289 步标签，丢弃了训练期末尾许多可用的短期监督。新方案增加部分标签窗口，但未知标签永不参与损失或梯度。新增窗口高度重叠，并不等价于新增同样数量的独立数据。"),
c("protocol = read(ROOT / 'runs/main/protocol.json')\ndisplay(pd.DataFrame(protocol['matrix'])[['name','quantile','partial_targets','metric_weight','peak_weight','scale_weight','seasonal_context','stride','hidden','lookback']])\ndisplay(pd.read_csv(REPORTS / 'training_coverage.csv'))\nextra=ROOT/'runs/phase2/protocol.json'\nif extra.exists(): display(pd.DataFrame(read(extra)['matrix'])[['name','partial_targets','lr','batch_size','stride','metric_weight']])"),
m("## 掩码损失的直觉\n\n若一个训练起点之后只有 6 个已知值，只训练前 6 步，后 283 步不补标签。由于短期标签更常见，每一步按覆盖数量的倒数加权，使短期预测不会仅凭样本多而主导训练。\n\n记掩码为 m，预测步覆盖数为 N_h，窗口数为 N，权重 w_h=N/N_h。基本目标为 sum(m*w*pinball(error)) / sum(m*w)。误差在训练期按小区标准差缩放的对数空间计算；峰值、近期和尺度加权是分别登记的对照。"),
c("origin, cutoff, horizon = 714, 720, 289\nknown = origin + np.arange(horizon) < cutoff\nprint('已知标签数：', int(known.sum()), '；未知标签数：', int((~known).sum()))\nassert known.sum() == 6"),
m("## 开发折选型\n\n只用起点 720、864、1008 的三个开发折；它们重叠，不能作为三个独立统计样本。首批 24 组、随后登记的 6 组训练强度对照，分别先训练最多 20 轮，前四延长到最多 80 轮，连续 12 轮无改善早停。前两组运行 42、1903、2026 三个种子。"),
c("development = pd.read_csv(REPORTS / 'development.csv')\ndisplay(development.head(12))\ndisplay(Image(filename=str(REPORTS / 'development.png')))"),
m("## 单模型与种子平均\n\n比较固定种子 42、三个种子平均、前两配置各三个种子的等权平均，并保留上一轮冻结候选。没有利用重复历史成绩给小区手工换模型。"),
c("display(pd.read_csv(REPORTS / 'seed_candidates.csv'))\ndisplay(pd.read_csv(REPORTS / 'individual_seeds.csv'))\nprint('选中：', result['selected_name'])\np=REPORTS/'fixed_member_comparison.csv'\nif p.exists(): display(pd.read_csv(p))\nprint('开发相对误差：', result['previous_development_relative_mean'], '→', result['development_relative_mean'])"),
m("## 固定轮数重新训练\n\n历史回测和正式候选均从随机权重开始；训练轮数取对应种子开发折最佳轮数的中位数。最终历史区间不再用于选择轮数。"),
c("display(pd.DataFrame([{'seed':x['config']['seed'],'epochs':x['epochs'],**x['config']} for x in result['members']]))\np=REPORTS/'learning_curves.png'\nif p.exists(): display(Image(filename=str(p)))"),
m("## 分时段和峰值分析\n\n诊断用于解释结果，不根据这一段已经公开的历史数据重新挑选候选。"),
c("p=REPORTS/'segments.csv'\nif p.exists(): display(pd.read_csv(p).round(3))\nelse: print('本轮保留上一轮模型；沿用原诊断。')"),
m("## 成本、可复现性与候选\n\n完整 217×289 任务，CUDA 同步、预热三次、计时二十次。冷启动口径是模型加载、特征构造和第一次预测，不包含 Python 和 CUDA 上下文启动。预训练模型历史训练成本未知。"),
c("costs = pd.DataFrame([{'model':'本轮','median_s':result['benchmark']['median_seconds'],'p95_s':result['benchmark']['p95_seconds']},{'model':'上一轮 LSTM','median_s':result['previous_benchmark']['median_seconds'],'p95_s':result['previous_benchmark']['p95_seconds']},{'model':'融合参考','median_s':result['foundation_benchmark']['median_seconds'],'p95_s':result['foundation_benchmark']['p95_seconds']}])\ndisplay(costs)\nprint('本轮新增 GPU 阶段占用小时：', round(result['added_occupied_gpu_hours'],4))\nprint('累计小时：', round(result['total_occupied_gpu_hours'],4))\ncandidate = ROOT/'runs/main/candidate.csv'\nif candidate.exists():\n    frame=pd.read_csv(candidate)\n    assert frame.shape==(289,218)\n    assert frame.columns.tolist()==['timestamp']+[f'Cell_{i:03}' for i in range(1,218)]\n    assert np.isfinite(frame.iloc[:,1:].to_numpy()).all() and (frame.iloc[:,1:]>=0).all().all()\n    print('候选检查通过；未提交。')"),
m("## 必须保留的结论边界\n\n真正的泛化胜负仍需官方隐藏测试集验证。所有历史检验结果已经曝光，后续优化只能报告为探索性结果。模型容量、GPU 利用率和精度分别反映不同性质；更多参数与更高利用率不保证误差更低。\n\n学习思考：为什么部分标签可以安全使用，而用季节基线替未知标签制造真值会改变学习目标？为什么降低分位数可能改善 MAPE 却损害 RMSE？为什么重叠窗口数量增长不能直接当成独立样本量增长？"),
c("print('数据 SHA256：', result['data']['train_sha256'])\nprint('代码 SHA256：', result['code_sha256'])\nchecks=ROOT/'runs/verification/delivery_checks.json'\nif checks.exists(): display(read(checks))")
]
nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'}
nbf.write(nb,path)
print('NOTEBOOK_WRITTEN',len(nb.cells),path)
