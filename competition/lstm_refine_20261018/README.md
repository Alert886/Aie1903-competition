# 纯 LSTM：已有模型互补与遮挡重建预训练

这是独立纯数据研究分支。训练只用比赛原始 1,728×217 数据，从随机权重开始，没有外部权重、外部数据、外部预测输入或蒸馏。所有旧目录只读；本轮不自动提交比赛。

先阅读 `runs/delivery_summary.json` 和已执行的 `output/jupyter-notebook/refine_experiment.ipynb`。`runs/cache_confirmation.json` 是固定纯缓存组合的六折结果；`runs/ssl_confirmation.json` 是本轮新训练模型及匹配控制。正收益表示相对该表明确列出的基准误差下降，不能把纯模型内部进步当成对强融合的提升。

纯缓存首选为 **0.75×pure9 + 0.25×日形状 LSTM 三种子均值**。六折相对 pure9 平均相对误差下降 **0.275877%**，MAE/RMSE/M3/M6 四项均值改善，MAPE 退步 0.192489%，4/6 窗口均值改善，最差单项退步 1.7694%。更保守的 90/10 组合下降 0.155954%，MAPE 仅退 0.007582%，5/6 窗口改善。两者距原 objective_blend 仍差 5.20048%/5.32552%，距最新已发布门控融合仍差 6.12637%/6.25229%。**旧纯模型默认与融合默认均未替换**。

父线程另行登记的“把该纯组合修正迁移到强融合”的 DEV 试验未找到合格候选，因此纯内部收益没有被包装成融合收益。预训练模型的结果和控制归因见本目录独立记录。

新训练的两个冻结结构均没有超过 pure9：normal_supervised@100 的三种子均值六折平均误差高 **0.518062%**；point_pretrain600→fine100 高 **2.483550%**。后者虽然比同总 700 次更新的监督控制平均好 1.378350%，但只赢 3/6 窗口，最差单指标退步 19.4761%；比同样 100 次预测微调的监督控制好 1.867587%，并不等于胜过已有最佳组合。它对低流量的相对误差尤其不稳，整体 MAPE 比 pure9 退步 9.624716%。延长微调在 DEV 上明显恶化，符合小数据下过拟合的迹象，但不能据此排除结构/损失不匹配的影响。

本轮 GPU 阶段共记账 **994.332441 秒（0.276203 小时）**。42/42 组固定权重 CUDA 重载逐位一致。独立父线程重新计算的指标、三种子均值、固定组合、选择顺序与匹配控制也通过核对；相邻根目录 `refinement_20261018/pure_independent_audit.json` 保存独立审计结果。

## 两项独立实验

1. **纯缓存互补**：11 个纯 LSTM 单头三种子均值各以 0.1、0.25、0.5 加入旧最佳 pure9，另加两种纯三头单纯形重加权，共 35 个候选。DEV-only 冻结最多两个。种子固定等权，没有挑种子，也没有外部模型参与系数选择。
2. **遮挡重建→预测微调**：共享多尺度 LSTM 先学习补出原始历史的缺失时间块，再学习 289 步预测。点头/正态头各比较直接监督、遮挡监督、200 步重建预训练、600 步重建预训练。预测检查点固定 100/300/600。额外监督检查点只用于同总更新量归因，不用于选型。

核心思想参考 [PatchTST 论文](https://arxiv.org/abs/2211.14730)和[官方 GitHub](https://github.com/yuqinie98/PatchTST)，但模型仍是自建 LSTM，未使用其代码、预训练权重或外部数据。该论文的收益不能直接推断到本项目的小样本数据。

每个 288 点历史分成 24 块，每块 12 点，随机遮挡 10 块，实际比例 10/24。所有小区同步遮挡，先置零隐藏值，再计算可见点均值/方差、平滑、全网统计与同伴相关。重建分支不读季节基线或任何预计算归一化/全网通道。测试会修改隐藏目标并验证输入完全不变。

**对照的边界**：masked-supervised 预测解码器仍读取基于过去数据的未遮挡季节基线。这不泄漏预测标签，但它不是完整隐藏全部历史辅助通道的控制。真正的重建预训练没有这一通道。

## 实验约束

- DEV 起点：720/864/1008；CONF 起点：576/1152/1439；正式全量起点：1728；预测长度均为 289。
- 每折预训练、微调、归一化、损失归一化和季节信息都限于该起点之前的训练前缀。预训练允许使用截止点处完整历史窗口，因为无需未来标签。
- 在 DEV 用 seed42 选择一次；之后固定 seed42/1903/2026 及等权平均，不因确认结果改模型或步数。
- 所有这些历史区间已多轮曝光且有重叠，是探索性历史回测，不能称为独立盲测。
- 五指标采用 `lstm_scratch/lstm_lab/core.py`：MAE/RMSE/MAPE，M3/M6 分别在真实值≥30万/100万的样本上算 MAPE。真实值分组只参与训练损失/评估，不用于推理路由。
- 环境固定 FP32、cuDNN deterministic、TF32关闭。严格 deterministic_algorithms 未开启，因此不声称重复训练逐位一致；固定权重重载单独检查。

## 直接复现候选

在 `数据竞赛` 目录运行。完整旧模型目录、原始数据与本目录应保留相邻结构。

```bash
# 已冻结纯缓存组合，适合快速检查；读取本目录内打包的纯预测成员
python -B lstm_refine_20261018/predict_frozen.py --family cache --candidate head09_alpha0p25 --origin 1728 --output pure_cached_candidate.csv

# 新训练候选的三个随机种子权重重新推理；读取实际权重和原始前缀
python -B lstm_refine_20261018/predict_frozen.py --family ssl --candidate candidate0 --origin 1728 --device cuda --output pure_ssl_candidate.csv

# 核验冻结的全部权重与 ALL7 预测，CUDA 要求逐位一致，CPU 有小数值容差
python -B lstm_refine_20261018/delivery.py audit --device cuda
```

这两个入口仅支持已冻结的七个起点；不是未经验证的新日期预测接口。候选 CSV 为 289 行，包含 `timestamp, Cell_001, ..., Cell_217` 共 218 列。正式时轴为 2024-12-06 23:00 至 2024-12-07 23:00。

## 重现研究流程

首次登记会拒绝覆盖已有协议；复做完整研究应复制到新目录并重新登记，不改历史结果。保留源码字节，不能转换旧冻结源码换行后继续使用旧权重身份。

```bash
cd lstm_refine_20261018
python -B cache_complement.py register
python -B cache_complement.py select
# 只有固定冻结之后才执行确认
python -B cache_complement.py confirm

python -B evaluate_ssl.py register
python -B reconstruction.py verify --device cpu
python -B reconstruction.py verify --device cuda
python -B reconstruction.py screen
python -B evaluate_ssl.py freeze
python -B evaluate_ssl.py dev_seeds
# 固定结构/轮数后导出三个种子、等权均值、七个起点
python -B evaluate_ssl.py final
python -B evaluate_ssl.py controls
python -B evaluate_ssl.py report
python -B delivery.py audit --device cuda
python -B delivery.py build
```

`run_ssl_dev.sh` 是本次服务器路径的启动器，其他服务器请调整脚本工作目录。模型支持 CPU/GPU；大矩阵建议 GPU。`runs/ssl_budget.json` 记录独立 GPU 阶段时长，上限 3,600 秒，包含验证失败和固定权重审计。程序中断的 active 预留必须核实并记账，不自动当免费重试。

## 依赖与交付层次

训练/权重重载依赖这三个原始源码文件及原始训练/测试模板：

- `../lstm_accuracy_next/accuracy.py`（配置、标准损失与运行设置）
- `../lstm_pure_next/pure_lstm.py`（前缀训练窗口和季节信息）
- `../lstm_scratch/lstm_lab/core.py` 与 `../lstm_scratch/data/cell_217_{train,test}.csv`

快速纯缓存复算使用本目录 `runs/cache_replay_inputs` 的两组 ALL7 纯预测，**不需要加载旧训练权重**。重做 35 组筛选还需要 `cache_protocol.json` 中列出的 11 组旧缓存及三种子原文件。重做比较表需要旧 `lstm_accuracy_next` pure9、`accuracy_seed_next` objective_blend 和 `foundation_gate_20261018` 最新门控 ALL7 缓存；它们仅用于独立评估，训练入口完全不读取这些预测。

`runs/frozen_predict_catalog.json` 绑定重建成员/权重哈希，`delivery_manifest.json` 绑定本目录交付文件。完整 history 保留全部搜索与失败权重；最小 replay 只需冻结成员及权重、其训练源码、原始数据、协议/冻结/哈希目录。未知 `.!!!` 文件和 `__pycache__` 排除且不删除。

CPU/GPU 的依赖版本与确定性状态写入每次 complete.json 和 verification.json。原先的 CUDA 正确性测试因 eval 模式调用 cuDNN 反向传播失败，已在任何 DEV 训练/评分之前修复，原源码、协议、登记、失败日志及维护记录均保存；这是测试修复，不是重新选参。
