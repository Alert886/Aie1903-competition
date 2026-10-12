from pathlib import Path
import nbformat as nbf
ROOT=Path(__file__).resolve().parent
path=ROOT/'output/jupyter-notebook/round4-results.ipynb'
nb=nbf.read(path,as_version=4) if path.exists() else nbf.v4.new_notebook()
m=nbf.v4.new_markdown_cell; c=nbf.v4.new_code_cell
nb.cells=[
m("# LSTM 第四轮：训练覆盖与目标变换\n\n本轮保留上一版冻结模型，比较首批 16 组及追加 4 组从随机权重开始的 LSTM 配置。历史检验区间已经曝光，以下只能称为重复回测，不是新盲测。"),
c("from pathlib import Path\nimport json, sys\nimport numpy as np\nimport pandas as pd\nfrom IPython.display import display, Image\nROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'research/model.py').exists())\nsys.path.insert(0,str(ROOT))\nREPORTS=ROOT/'runs/main/reports'\ndef read(path): return json.loads(Path(path).read_text(encoding='utf-8'))\nresult=read(REPORTS/'result.json')\nprint('历史已曝光：',result['history_is_exposed'],'比赛已提交：',result['submitted'])"),
m("## 当前与原融合方案差多少\n\n五项都越低越好。MAE、RMSE 单位与流量相同，MAPE、M3、M6 是百分数。比较采用五项误差比值的平均数，这是内部选型口径，不是官方综合分。"),
c("display(pd.read_csv(REPORTS/'repeated_historical_comparison.csv').round(4))\ndisplay(pd.read_csv(REPORTS/'error_changes.csv').round(2))\ndisplay(Image(filename=str(REPORTS/'error_changes.png')))\nprint('选中：',result['selected_name'],'；保留上一轮：',result['retained_previous'])\nprint('相对融合差距(%)：',round(result['difference_from_fusion_percent'],3))"),
m("## 更早的有效窗口\n\n输入 144 步只需要半天历史。旧实现仍从索引 288 才开始训练，因此较早的一段真实标签没有参与监督。配对对照固定输入长度和其他超参数，只改变能否使用早期窗口。\n\n例如截止点 720、窗口步长 3：允许 144 起点后，最早一段标签从 288 提前到 144；已有标签上的重复窗口也会变多。二者必须分别报告，不能把重复的窗口数量当成独立样本数。新增窗口也增加每轮更新次数；这些比较反映窗口利用和优化过程的联合影响，不证明孤立的数据量因果效应。"),
c("display(pd.read_csv(REPORTS/'training_coverage.csv'))\ndisplay(pd.read_csv(REPORTS/'matched_comparisons.csv').round(4))"),
m("## 未知标签如何处理\n\n起点 717、截止点 720 时，仅前三步有真实标签，后 286 步没有标签。损失和梯度必须排除未知部分；不同预测步以覆盖数的倒数加权。早期窗口若缺少同钟点历史，只给历史基线特征提供前缀均值回退，绝不据此制造未来标签。"),
c("from research.data import Bank,available_seasonal\nfrom research.model import Config\nfrom research.common import Data\nimport torch\ndata=Data()\ncfg=Config(lookback=144,early_windows=True,partial_targets=True,stride=3,seasonal=False)\nbank=Bank(data,720,cfg,'cpu')\nbatch=bank.batch(torch.tensor([0,bank.size-1]))\nprint('第一窗口：',bank.origins[0],'最后窗口：',bank.origins[-1])\nprint('最后窗口真实标签数：',int(batch['mask'][-1].sum()))\nassert batch['mask'][-1].sum()==3\nchanged=data.values.copy(); changed[144:]=1e18\nnp.testing.assert_array_equal(available_seasonal(data.values,144),available_seasonal(changed,144))\nprint('更改窗口未来数据不改变其历史基线。')"),
m("## 三种目标变换的直觉\n\n对数压缩大流量最明显；平方根保留更多峰值差异；asinh(y/s) 在小流量附近接近线性、大流量时接近对数。尺度 s 为训练前缀各小区的中位数。\n\n对小预测误差 e，变换后 MSE 近似为 g'(y)^2 e^2 / std(g(y))^2。因此忽略相同小区内的归一化常数，log1p 约按 e²/(1+y)² 加权，平方根约按 e²/(4y) 加权。这解释了为何目标变换可能改变峰值拟合的侧重。\n\n主候选也测试分位数损失；单调变换并不改变理想条件分位数的顺序，但会改变有限模型与优化过程中的误差权重。不能仅凭变换名称推断精度更高。配置字段 log_mse 为兼容旧接口保留，实际指所选变换空间的 MSE。"),
c("from research.data import encode\nfrom research.model import decode\nraw=np.array([[1.,1e3,1e6],[100.,3e5,1e7]])\nscale=np.array([100.,1e4,5e5])\nrows=[]\nfor transform in ['log1p','sqrt','asinh']:\n    encoded=encode(raw,transform,scale)\n    restored=decode(torch.tensor(encoded.T),{'transform_scale':torch.tensor(scale)},Config(transform=transform)).numpy().T\n    np.testing.assert_allclose(restored,raw,rtol=1e-12)\n    rows.append({'transform':transform,'roundtrip_max_error':float(np.max(np.abs(restored-raw)))})\ndisplay(pd.DataFrame(rows))"),
m("## 登记方案与开发折排名\n\n起点 720、864、1008 各独立训练。开发区间重叠，不能当作三个独立统计样本。16 组先训练至多 20 轮，前四延长至多 80 轮，连续 12 轮无改善早停；最初四个开发结果偏向一天输入，因此在冻结前另行登记四个一天输入的变换/损失对照。它们属于自适应探索，不声称事先固定。每阶段前四延长训练，最后统一选前两组各运行三个种子。"),
c("protocol=read(ROOT/'runs/main/protocol.json')\ndisplay(pd.DataFrame(protocol['matrix'])[['name','lookback','early_windows','transform','partial_targets','loss','lr','quantile','metric_weight']])\nextra=ROOT/'runs/phase2/protocol.json'\nif extra.exists(): display(pd.DataFrame(read(extra)['matrix'])[['name','lookback','transform','loss','metric_weight']])\ndisplay(pd.read_csv(REPORTS/'development.csv'))\ndisplay(Image(filename=str(REPORTS/'development.png')))"),
m("## 多种子与冻结\n\n比较固定种子 42、三个种子平均、前两配置六成员平均以及上一版候选。只有开发折改善才更换主候选。冻结后，每个成员的训练轮数取自身三个开发折最佳轮数的中位数，不由重复历史分数决定。"),
c("display(pd.read_csv(REPORTS/'seed_candidates.csv'))\ndisplay(pd.read_csv(REPORTS/'individual_seeds.csv'))\ndisplay(pd.DataFrame([{'epochs':m['epochs'],**m['config']} for m in result['members']]))\np=REPORTS/'learning_curves.png'\nif p.exists(): display(Image(filename=str(p)))"),
m("## 时段与峰值诊断\n\n这些已经公开的历史分数只帮助解释误差，不用于在小区间重新混搭模型或筛选种子。"),
c("for name in ['segments.csv','fixed_member_comparison.csv']:\n    p=REPORTS/name\n    if p.exists(): display(pd.read_csv(p).round(4))\np=REPORTS/'forecast_examples.png'\nif p.exists(): display(Image(filename=str(p)))"),
m("## 成本与可复现性\n\n同一台 5090 上计时完整 217×289 任务，预热 3 次后同步 CUDA 计时 20 次。报告中位数与 P95。冷启动口径包括模型加载和第一次特征/预测，不含 Python/CUDA 上下文初始化。预训练模型历史训练成本未知。"),
c("rows=[]\nfor label,key in [('本轮','benchmark'),('上一轮','previous_benchmark'),('融合参考','foundation_benchmark')]:\n    b=result[key]; rows.append({'model':label,'median_s':b['median_seconds'],'p95_s':b['p95_seconds']})\ndisplay(pd.DataFrame(rows))\nprint('新增 GPU 阶段占用小时：',round(result['added_occupied_gpu_hours'],4),'累计：',round(result['total_occupied_gpu_hours'],4))\nprint('代码 SHA256：',result['code_sha256'])\nprint('训练数据 SHA256：',result['data']['train_sha256'])\nchecks=ROOT/'runs/verification/delivery_checks.json'\nif checks.exists(): display(read(checks))"),
m("## 候选核验与学习思考\n\n旧文件保留，未自动提交。若开发折未改善，沿用上一版候选，不能凭重复历史检验挑一个更好看的模型。\n\n学习问题：新增窗口究竟增加了独立时间点，还是仅改变同一标签出现次数？为什么平方根 MSE 与相对误差 MSE 不等价？更高 GPU 利用率能否证明模型更好？"),
c("from research.common import PREVIOUS\np=(PREVIOUS if result['retained_previous'] else ROOT)/'runs/main/candidate.csv'\nframe=pd.read_csv(p)\nassert frame.shape==(289,218) and frame.columns.tolist()==['timestamp',*data.columns]\nassert np.isfinite(frame.iloc[:,1:]).all().all() and (frame.iloc[:,1:]>=0).all().all()\nassert pd.DatetimeIndex(pd.to_datetime(frame.timestamp)).as_unit('ns').equals(data.timestamps[1728:1728+289].as_unit('ns'))\nprint('候选形状、时间戳、列顺序、非负有限值检查通过。')\nprint('实际使用文件：',p)")
]
nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'}
nbf.write(nb,path)
print('NOTEBOOK_WRITTEN',len(nb.cells),path)
