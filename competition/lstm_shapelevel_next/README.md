# 纯模型：日形状、水平与峰值双LSTM

从随机权重训练，只使用比赛原始 CSV。复用标准数据读取/评分组件，不使用旧模型权重、外部模型预测或蒸馏。旧纯主基准仍是 `lstm_accuracy_next` 九网络；midband 没有替换它。当前融合只做独立评估。

**结论：本轮两个固定候选均未超过旧纯九网络，保留完整失败记录，不替换纯模型主方案。**

## 固定方案与结果

18结构 = 3水平锚点 × 3专家组合 × 2日形状平滑宽度。检查点100/250/500/1000，DEV720/864/1008选择最多两个结构后冻结；不根据CONF576/1152/1439重新选结构、步数或种子。随后先补固定结构三种子DEV平均供根联合登记，再进行CONF；种子42/1903/2026等权平均，不能挑最佳seed。所有历史已曝光且部分重叠，不是盲测。

正数为误差改善；对强融合“差距”的正数则表示纯模型较差。以下均为六区间五指标相对误差比的平均变化。

|候选|固定配方|比旧纯九网络改善|改善区间|五项均值全改善|对当前联合强融合差距|
|---|---|---:|---:|---|---:|
|candidate0|recent_log_s13@250|-1.0758%|1/6|False|+6.3806%|
|candidate1|recent_mean_s13@250|-1.6792%|1/6|False|+7.0157%|

|候选|MAE|RMSE|MAPE|M3|M6|
|---|---:|---:|---:|---:|---:|
|candidate0|-0.8308%|-0.4898%|-3.8300%|+1.1297%|-1.3582%|
|candidate1|-0.8846%|-0.6304%|-6.8391%|+0.6253%|-0.6673%|

开发矩阵72个结构/检查点中，0个综合平均改善，0个五项均值全改善。全部失败保留在 `reports/development_all.csv`，三种子逐折结果在 `reports/metric_gains.csv`。候选编号完全由DEV冻结顺序决定，报告不按CONF改名或替换主候选。每个候选还与同锚点、平滑、步数、种子的log-only模型作匹配对照，结果在 `reports/matched_controls.csv`；选中本来就是log-only时，对照为自身。

## 机制及因果边界

每个训练/预测窗口只取起点之前最多5个完整288点日块。先对 log1p 流量逐日去均值，按0.5的日间衰减平均日形状；平滑只在这个可见日形状内部循环，宽度1或13。水平锚点分别为最近一天均值、去季节后最近24点均值、两者各半。第289步仅重复历史首相位，不读取起点及之后的流量。

慢LSTM读取12点平均序列，输出25个插值水平结点；快LSTM读取6点patch，输出73个插值形状结点。形状分支减去其**自身预测**的均值，不使用未来真值中心化。两者分工有助于区分“全天抬高”与“局部峰谷变化”。例如过去日均值增加而形状不变时，水平支路可调整整体流量，快支路不必逐点重学整条曲线。

原始流量专家额外预测正倍数修正，训练时按该折训练前缀的小区原始均值归一化，再按训练基线误差缩放，降低大流量小区独占梯度的风险。专家组合比较log单头、50/50、可见预测基线量级门控；门控不按未来真实流量分组。训练目标固定为log pinball和官方五项归一化损失，双头另加0.25原始尺度归一化MSE；本轮没有重复midband损失权重扫描。

研究依据是 [ES-dRNN的因果季节/水平分解](https://arxiv.org/abs/2112.02663)、[N-HiTS的多分辨率与插值设计](https://arxiv.org/abs/2201.12886)，并查阅 [ES-RNN作者代码](https://github.com/slaweks17/ES_RNN)。这里自行实现不同的双LSTM，只借鉴设计原则，不是论文完整复现，也不声称发明新算法。

## 文件与复现

- `protocol.json`、`runs/registration.json`、`runs/frozen.json`：预登记、源代码/数据哈希、DEV选择。
- `runs/dev_seed_coordination.json`、`runs/dev_seed_metadata.json`：固定结构三seed DEV平均交接，无重新选型。
- `output/jupyter-notebook/shape-level.ipynb`：执行后的分析Notebook。
- `runs/summary.json`、`reports/`：所有候选、失败、流量及跨度诊断、匹配控制。
- `runs/final/candidate0/equal_average/candidate.csv`、`candidate1/...`：固定三seed候选；seed42/1903/2026单模型CSV也保留。预测NPY覆盖全部7起点。
- `runs/models/`：随机训练权重、配置、步数、损失日志。固定权重CPU/CUDA重建通过；同seed重新训练不承诺逐位一致，见环境中的确定性设置。
- `runs/verification_cpu.json`、`runs/verification_cuda.json`、`runs/prefix_all.json`、`runs/reload.json`、`runs/cpu_validation.json`：小批量学习、遮罩外label、前缀、第289步、重载与CSV检查。
- `environment.json`、`delivery_manifest.json`：依赖和交付哈希。未知 `.!!!` 文件保留原处并排除；本轮GPU阶段计账 0.218183 小时。

```bash
python package.py verify
python predict_shape.py --candidate candidate0 --device cpu --output rebuilt.csv
python predict_shape.py --candidate candidate1 --device cuda --seed 42 --output rebuilt_seed42.csv
# 保留清单时先复制目录，以下检查会刷新验证日志
python checks.py --device cpu
python prefix_all.py
# 重跑已登记DEV矩阵，身份匹配的既有运行会跳过
python shapelevel.py screen
```

保留同级 `lstm_pure_next`、`lstm_scratch` 与原始数据目录。服务器目录 `/ai/aiaiai/aie1903-next-20261013/lstm_shapelevel_next`，Python 为父目录 `.venv/bin/python`。不自动提交比赛或覆盖旧候选。
