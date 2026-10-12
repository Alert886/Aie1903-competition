# LSTM 退步诊断与稳健融合

本轮已完成。结果入口为 `reports/report.html` 和已执行的 `output/jupyter-notebook/robust-fusion.ipynb`。

## 结论

- 上一轮 MAPE 增加 4.7099 个百分点，低于 10 万的真实流量点贡献净增量的 97.235%。相同 652 次更新、相同三种子下，log1p 与 sqrt 目标的 MAPE 分别为 46.1047% 和 55.9629%；sqrt 的 RMSE 更低。这是指标权衡，不能简单用“模型太小”解释。
- 相同轮数对应不同更新次数。受控实验显示更多更新损伤 MAE/RMSE，却改善 MAPE；所以也不能简单断定训练太久是全部原因。旧两条分支的预测逐元素复现，详见 `runs/mechanism`。
- 新方案为 `log_metric25`、三个种子 42/1903/2026、各 300 次更新。独立 LSTM 没有超过原融合；此次直接按融合在最差开发折的表现选型。
- 采用有界 log1p 相对修正，权重 0.1，修正前对数比截断到 ±log(1.5)。对“原预测加一”的最大改变为约 -3.97% / +4.14%，不是普通 90%/10% 算术平均。
- 对齐原融合的六个起点均通过均衡标准，平均误差改善 0.184%–0.408%；新版 LoRA + 平滑方案已有精确缓存的四个历史起点也均通过，改善 0.180%–0.347%。每折至少三项改善、平均误差降低、单项退步不超过 2%，不代表每项都更好。
- 720、864、1008 用于选择；冻结后扩展到 576、1152，1439 为已曝光历史压力检验。数据相互重叠且已经被查看，不是独立盲测。部分配对时间块重采样区间跨 0，未修正多次选型偏差；隐藏测试优势未知。

## 文件

- `runs/final/enhanced_frozen_candidate.csv`：在新版原方案基础上的新实验候选。
- `runs/final/aligned_original_candidate.csv`：在对齐原融合基础上的新实验候选。
- `runs/steps/frozen.json`：开发选择与冻结证据。
- `runs/steps/log_metric25/seed*/1728/step0300.pt`：正式候选的三个权重。
- `runs/final/scores.csv`、`bootstrap.json`：逐区间与不确定性。
- `runs/diagnostics`、`runs/mechanism`：误差分解、解释性对照。
- `runs/steps/screening.json`：全部固定更新次数配置，含失败结果。
- `runs/delivery_checks.json`：CPU 重载、候选哈希、Notebook 核验。

旧模型和候选保留，未自动提交。融合预测不会作为 LSTM 教师标签；基础模型预训练成本未知。

## 复现预测

沿用已锁定 PyTorch 环境。解压交付包时保留同级 `lstm_scratch` 和提供的基础预测 CSV。CPU 能复现；GPU 需兼容 5090 的构建。

```bash
python predict.py --device cpu --foundation ../forecast/research_round5_20261012/extension/cell_217_round5_candidate.csv --out runs/reproduced_candidate.csv
python predict.py --benchmark
```

第一条从三个权重重新计算 LSTM 并融合；不会覆盖已存在输出。CPU 与 GPU 有浮点差异，交付核验采用 rtol=2e-4、atol=1。GPU 重载结果逐元素一致。第二条只测 LSTM 与融合，基础模型推理要另外执行。

## 复现训练与分析

保留原有完整交付中的同级项目 `lstm_refinement`、`lstm_round4`、`lstm_hybrid`、`forecast`，以复现历史比较。不得直接修改已冻结源码、JSON 或候选。需要重新实验时复制项目到独立目录，并给新输出重新登记协议。

```bash
python verify.py
python step_experiment.py screen
python step_experiment.py stability
python finalize.py
python report.py
```

已完成运行会使用身份一致的缓存或拒绝覆盖最终结果。`run.sh`、`run_finalize.sh` 是本次服务器执行记录，后者含当次进程号，不可当作通用启动器。`mechanism_audit.py` 的旧分支复现需要服务器上的原第四轮目录；这项解释性试验不参与选型。

协议先登记再运行；所有 GPU 工作串行，继续计入最初 48 小时共享账本，本轮设额外 4 小时上限。没有使用第二台服务器，也没有安装或更改依赖。
