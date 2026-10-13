# 本轮优化：四项指标改善与推理加速

保留了一个**折中候选**：周期 LSTM + 原融合 + 减半的负载校准。六个历史区间各有四项改善；六区间五项相对误差平均下降 **0.0740%**，MAPE 最大退步 **0.9175%**。三个随机种子分别改善 0.0740%、0.0706%、0.0598%，均满足每区间四项改善。

最早区间的五项平均误差仍退步 0.0439%，所以不属于“每个区间综合误差都下降”的升级。所有区间已经多次曝光且重叠，不能据此保证隐藏测试收益。旧默认方案保持不变，候选未提交比赛。

## 先看什么

1. `reports/RESULTS.md`：逐区间结果、三种子、失败实验、成本与结论边界。
2. `output/jupyter-notebook/next-fusion.ipynb`：已从头执行的分析 Notebook；只读结果，不自动训练。
3. `runs/tradeoff_final/cycle_lstm_guarded_seed42.csv`：新增折中候选，289 行 ×（时间戳 + 217 小区）。
4. `runs/accelerated_final/candidate.csv`：原方案预测的加速重载版本，只有浮点舍入差异，精度未改善。
5. `runs/delivery_summary.json`、`reports/selected_metrics.csv`：可供程序读取的结论与五指标表。

## 目录依赖

本轮为增量工程，需要原交付包中的同级 `fusion_frontier/`、`lstm_robust/`、`lstm_scratch/` 和数据/基础模型预测缓存。保持原目录布局。已有团队 GitHub 工程及其 release 附件包含旧依赖；新增增量包解压到这些目录的父目录，让它新增 `fusion_next/`，无需修改旧文件。

```text
数据竞赛/
  fusion_next/       # 本轮
  fusion_frontier/   # 比较基准、旧树、经验证的预测
  lstm_robust/       # 原三个种子的 LSTM 权重
  lstm_scratch/      # 公共数据、评分、基础预测缓存
  forecast/         # 原工程相关代码/资源
```

服务器本轮目录位于 `/ai/aiaiai/aie1903-next-20261013/fusion_next`，独立 Python 位于父目录 `.venv/bin/python`。环境为 Python 3.12、PyTorch 2.11.0+cu128、RTX 5090。完整 Linux 依赖快照见 `environment.lock.txt`；不要将包含 CUDA Linux 包的快照直接安装到 Windows。CPU 重载在 Windows Python 3.13 / PyTorch 2.11 已验证。

## 怎么运行

在 `fusion_next` 中执行，下面的 `python` 指上述环境或兼容的现有环境。预测只加载权重，不重新训练；输出路径必须尚不存在。

```bash
# 原方案精度不变的快速推理，仍作为默认选择
python inference.py predict --device cuda --out my_previous_fast.csv

# 明确选择新的四指标折中候选
python tradeoff_predict.py --device cuda --out my_cycle_lstm_tradeoff.csv

# 没有 GPU 也可以重载，两条命令都支持 --device cpu
python tradeoff_predict.py --device cpu --out my_cycle_lstm_cpu.csv

# 核验七个起点的重载一致性；CPU 也可执行
python tradeoff_predict.py --device cuda --origins 576 720 864 1008 1152 1439 1728

# 同机串行测速：3 次预热，20 次同步计时
python inference.py benchmark --device cuda
python tradeoff_predict.py --device cuda --benchmark

# 重新计算报告；执行后 Notebook 会重新变成未执行状态，可在 Jupyter 中运行全部
python build_report.py

# 检查交付包文件哈希（无需 ML 依赖；重跑并改写结果后相应哈希将变化）
python package_delivery.py verify
```

服务器最后一次测量：原方案加速版融合时间约 91.06 → 25.30 ms；新增周期 LSTM 的折中版减少约 66%。这些计时包含每次特征构造与完整融合，**不含 Chronos / TimesFM / LoRA 基础模型推理**，这些预测使用已校验缓存。不是完整大模型端到端提速。

## 训练与实验记录

`neural.py` 是从随机初始化训练的周期/聚合 LSTM、MLP，未使用外部权重、教师预测或外部数据。整个融合仍依赖原基础模型，历史误差树也使用已兑现的原模型预测，不能把整体称为完全自主训练。

```bash
# 验证梯度、固定小批量学习、前缀扰动、289 步相位、权重重载
python neural.py verify

# 配置 0 是最终辅助分支：cycle_lstm、lookback=144、600 更新步
# 存在且配置一致的完成记录会复用，避免无意重复训练
python neural.py train --config 0 --origins 1728 --seed 42

# 其他开发配置的搜索入口（已有结果会复用）
python trees.py
python neural.py screen
python screen_next.py
```

配置、源文件哈希、数据哈希、随机种子、损失记录、权重在 `runs/neural/`。本轮新增最终权重是 `runs/neural/cycle_lstm_l144_q0.4_m0.25_k73/seed42/1728/step0600.pt`。三个种子的复验保存在 `runs/tradeoff_stability.json`。

实验分三次明确登记：

- 第一轮：`protocol.json` → `runs/frozen.json` → `runs/confirmation.json`。两个平均改善较大的树配方未满足每区间四项要求。
- 第二轮：`runs/margin_protocol.json` → `runs/margin_frozen.json` → `runs/margin_confirmation.json`。四项最大最小改进，仍存在 MAPE 代价。
- 固定减半检查：`runs/guard_protocol.json` → `runs/guard_frozen.json` → `runs/guard_confirmation.json`。没有重新搜索权重；保留符合用户四项条件的折中结果。

这些不是三个独立盲测。冻结与确认命令故意拒绝覆盖，重新研究请另建实验副本，不删除原冻结记录。第二轮启动必须用 `margin_runner.py`，它处理旧工程同名模块冲突；两次导入失败日志也已保留，均发生在评分前。

`predict.py`、`fast_pipeline.py` 对应第一轮不合格的树候选，属于失败实验复现；`predict.py` 要求显式 `--experimental`，不要当作默认入口。`inference.py` 和 `tradeoff_predict.py` 是当前可用入口。

## 文件安全与验证

没有保存服务器密码或访问令牌。旧候选、模型与环境未覆盖。本轮使用独立持久目录。初次 cuDNN 验证的训练/评估模式问题和模块导入问题均已修复，失败日志单独留存。GPU 与 CPU 有正常浮点差异，以日志中的数值容差核验，不宣称所有平台逐位一致。

已验证六区间指标重算、三种子、前缀不变性、289 步季节索引、保存/重载、GPU 树与原 LightGBM 输出一致、CSV 时间戳/列序/有限非负。源码与结果清单见 `delivery_manifest.json`。本增量尚未上传 GitHub，也未向队友发送消息。
