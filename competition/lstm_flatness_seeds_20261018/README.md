# 固定 SAM 配方的三种子方差检验

本轮已完成，**冻结为空，停止于 DEV**。未读取本轮 CONF、未训练 1728 正式起点模型、未生成正式 CSV。GPU 已释放，旧轮及现有默认方案保持不变。

## 已验证结果

下表为三个开发窗口的五指标等权相对误差；正数表示误差下降，不是官方综合分，也不是六折成绩。

| 三种子 SAM＋SWA 候选的参考 | 平均误差下降 | 改善指标均值 | 改善窗口 | 最坏单项退步 |
|---|---:|---:|---:|---:|
| 当前最佳纯组合 bestpure | **−0.341564%** | 1/5 | 1/3 | 3.089531% |
| 旧 pure9 组合 | +0.072598% | 1/5 | 1/3 | 2.243620% |
| 已发布 hybrid | −7.326060% | 0/5 | 0/3 | 15.208066% |
| 同三种子、同600更新 AdamW控制 | +3.036851% | 5/5 | 2/3 | 1.133435% |
| 原配方 seed42 单模型 | +0.503817% | 5/5 | 2/3 | 2.058533% |

三种子平均确实改善了单种子预测，但仍未达到最佳纯组合升级门槛。相对 bestpure，MAPE 均值改善 3.186936%，MAE/RMSE/M3/M6 分别退步 0.701228%/0.624649%/2.853346%/0.715536%。不能因比旧 pure9 平均略好，就忽略其只有一项指标改善和超出 2% 的单项退步。

候选各单种子相对 bestpure 的平均误差分别高 0.851984%（42）、0.728211%（1903）、0.777043%（2026），三者均低于同种子的 AdamW控制；等权平均进一步缩小误差。这个结果支持方差降低和匹配训练收益，但不证明已达到主模型升级标准。

## 实验设计

本轮是在看到旧轮单种子 DEV 成绩后独立登记的后续检验，不修改 `lstm_flatness_20261018` 的空冻结结论。旧单种子候选比 pure9 组合差 0.433%，因此检验差距是否部分来自随机初始化方差；不保证三种子平均一定更好。

唯一候选为 `normal_sam005_swa50_step600`：42、1903、2026 三种子的预测按 float64 等权平均。唯一控制为同三种子的 `normal_adamw_raw_step600`，只做诊断，不可被选为主方案。种子 42 是既有非独立证据，复用原权重/预测并固定哈希；1903、2026 从随机权重训练。不得新增头、检查点、损失、种子权重或择窗替换。

新训练共 12 次：2 方法 × 2 新种子 × 3 开发起点（720、864、1008）。网络、损失、600 次更新、窗口采样、dropout 随机流、SAM 与 SWA 公式均通过只读导入复用原实现。只使用比赛原始历史训练；旧预测和其他模型仅用于评估及既定种子平均，不进入新种子训练。

主要门槛为已有最佳纯组合 `lstm_refine_20261018/runs/cache_final/head09_alpha0p25`：平均误差比小于 `1−1e−8`、至少四项指标均值及至少两个开发窗口改善超过 `1e−8`、所有窗口指标比不超过 `1.02+1e−8`。pure9 和发布混合方案仅作为报告参考，不影响资格。只冻结这个唯一配方或空冻结；没有新的搜索排序。

SAM 每次更新需要两次前反向，对照 AdamW 只需一次。两者同初始化、同更新数与同样本，但不是同计算量。本轮不再扩充双计算预算控制。三种子均值与其单种子结果均完整记录，不挑最好种子。

预估新增 GPU 阶段约 3–5 分钟，实际新增训练与CUDA审计共 **130.407336 秒（0.036224 GPU小时）**，独立账本上限20分钟。旧 seed42 训练已在上一轮记账，本数字只计本轮新增消耗，不能称整个三种子模型的全部训练成本。GPU 授权通过另存绑定协议 SHA 的 `runs/gpu_authorization.json` 提供。开发冻结为空，因此没有申请或执行后续确认。

## 核验与交付

- `runs/cpu_checks.json`：四组新种子/方法短步与旧实现逐位等价、下一步随机流一致；SWA56状态公式、前缀/289步、重载及种子42文件哈希检查通过。
- `revisions/cpu_precheck_v1`、`v2`：正式成绩前的预检修订快照。修正了跨CPU/CUDA构建初始化不应要求逐位相同，以及旧同名evaluator的导入路径遮蔽；训练配方和旧记录未修改。
- `runs/models/{candidate|control}/{1903|2026}/{720|864|1008}`：12份新增模型权重、预测和元数据。6份seed42模型仍在旧目录，由协议固定文件哈希，不复制覆盖。
- `runs/development_mean/{candidate|control}/{origin}.npy`：六份float64等权预测平均；`replay_mean.py`可仅用NumPy逐位重建。
- `runs/audit_cuda.json`：18份模型重载与未来流量替换检查全部通过，最大预测差0。
- `runs/independent_metrics_audit.json`：不导入训练代码，独立重建六份均值、复算28组指标对比、核验18份权重与预测哈希及唯一候选资格；两端复算通过。
- `runs/all_dev_results.json`、`runs/frozen.json`、`runs/delivery_summary.json`：所有结果、空冻结、预算与限制。
- `output/jupyter-notebook/seed-variance.ipynb`：已执行的分析Notebook，11个单元、5个代码单元。

训练环境为PyTorch2.11.0+cu128、RTX5090，依赖快照见`requirements-training.txt`。当前CPU环境为2.11.0+cpu；只要求同环境固定权重推理一致，不承诺跨构建的初始化或重训逐位一致。

## 复现入口

入口：

```bash
python -B evaluate.py register  # 只运行一次，锁定源码/数据/旧种子/参考哈希
python -B checks.py            # CPU 短步等价、前缀、第289步、重载及平均公式
# 主线程批准并提供 GPU 令牌之后：
python -B seeds.py screen
python -B seeds.py audit --device cuda
python -B evaluate.py select
python -B audit_results.py
python -B summarize.py
```

上述训练入口属于原实验登记，交付后应在新隔离目录重跑，避免覆盖已冻结证据：

```bash
python -B prepare_reproduction.py --project-dir /tmp/flatness-seeds-rerun
cd /tmp/flatness-seeds-rerun/lstm_flatness_seeds_20261018
python -B checks.py
python -B seeds.py screen
python -B seeds.py audit --device cuda
python -B evaluate.py select
python -B audit_results.py
```

隔离工具复制固定源码、原始数据、九个DEV评分参考、六个旧seed42模型及元数据，不复制新增种子权重/成绩。已验证50个输入文件的隔离复现目录；种子42复用是本实验配方的一部分。

只回放已有预测，不训练：

```bash
python -B replay_mean.py --role candidate --origin 720 --output /tmp/sam-three-seeds-720.npy
```

相邻旧目录依赖均由协议/登记的哈希锁定：`lstm_flatness_20261018` 的优化器、种子42证据；`lstm_accuracy_next/accuracy.py`、`lstm_pure_next/pure_lstm.py`、`lstm_scratch/lstm_lab/core.py`；原始CSV和三类参考各三个DEV数组。评分参考不进入新模型训练。`delivery_manifest.json`仅清点本目录，外部依赖由`protocol.json`及`runs/registration.json`固定。未知`.!!!`文件不读取、不删除、不打包。

预登记见 `protocol.json`、`runs/registration.json`；所有新产物均在本目录。旧目录保持只读。历史窗口已曝光且重叠，不称为盲测；三个种子的描述性差异也不能被当成可靠的统计显著性证明。
