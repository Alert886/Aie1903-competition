# LSTM 第四轮：早期窗口与目标变换

此轮承接 `lstm_refinement` 的冻结六成员模型，继续从随机初始化训练。只用三个开发折选型。1439 起点的历史结果已公开，此后只能称为重复回测；真正泛化胜负仍需官方隐藏测试。

## 这轮改变什么

16 组配置比较以下机制，完整矩阵写入 `runs/main/protocol.json`：

- 输入长度 288 / 144 / 96。每种短输入保留从 288 开始的对照，再单独允许从其输入长度开始构造训练窗口，以区分输入长度与更早标签的影响。
- `log1p(y)`、`sqrt(y)`、`asinh(y/s)` 三种目标变换，`s` 为当前训练折各小区流量中位数，最小为 1。
- 部分真实标签、完整标签、分位数和五指标辅助损失的对照。所有标签必须在该折截止之前；缺失标签的梯度严格为零。

短于一天的早期窗口若缺少同钟点历史，历史基线特征回退到该窗口之前可见流量的几何平均。它只用于历史特征/误差归一化，从不伪造训练标签。`asinh` 尺度和标准化参数只拟合训练前缀。`log_mse` 选项为兼容旧 CLI 保留名称，实际含义是所选变换空间、按小区标准差归一化的 MSE；不能把平方根空间 MSE 写成对数 MSE。

网络仍采用随机初始化的共享 LSTM，包含历史分块、多尺度编码、历史跨小区投影、窗口归一化和未来时间查询。没有预训练权重、外部数据、教师模型预测或蒸馏。

## 复现

在此目录使用此前锁定的独立环境。目录旁保留 `lstm_scratch` 与 `lstm_refinement`；也可通过 `AIE1903_BASE_PROJECT` 和 `AIE1903_PREVIOUS_PROJECT` 指定位置。服务器沿用 `/root/aie1903_lstm_20261012/.venv/bin/python`。

```bash
python -m unittest discover -s tests -v
python gpu_smoke.py
python -m research search --out runs/reproduce
python -m research stability --out runs/reproduce
python -m research freeze --out runs/reproduce
python -m research finalize --out runs/reproduce
python -m research verify --out runs/reproduce
```

先各训练至多 20 轮，前四配置延长到最多 80 轮（连续 12 轮无改善早停），前两配置使用 42、1903、2026 三个种子。比较单模型、三种子均值、两配置六成员均值及上一轮冻结候选。若开发折没有改善，主方案继续保留上一轮结果。

每个种子在重复历史回测和正式候选重训时，固定使用该种子三个开发折最佳轮数的中位数。不能用重复历史结果重选轮数。`train`、`backtest`、`predict`、`benchmark` 入口和参数见 `python -m research --help`。

`run_iteration.sh` 为本次服务器串行执行脚本，包含绝对路径。所有 GPU 阶段共用原始 48 小时总预算账本，不启用第二台服务器。旧代码、权重和候选保持原样；比赛提交不自动执行。

## 结果入口

本轮已完成 20 组配置和前两组各三个种子。冻结方案为 `control288` 与 `long_sqrt_pinball` 六成员均值：开发相对误差均值从 1.036576 改善到 1.034291，但重复历史误差比值从 1.051992 变差到 1.072793。**本轮没有证实泛化改善**，不根据历史结果回选模型，旧候选仍保留。

最终六成员预测的同机预热中位数 0.08469 秒、P95 0.08749 秒，完整任务为 217×289。累计 GPU 阶段占用 2.26646 小时，本轮新增 0.93265 小时。服务器九项测试、CPU 权重重载、Notebook 执行及候选检查通过。融合实验另见同级 `lstm_hybrid/summary.html`。

训练完成后阅读 `runs/main/reports/report.html` 或 `output/jupyter-notebook/round4-results.ipynb`。配对机制结果见 `matched_comparisons.csv`；独立标签时刻覆盖与重复窗口数量见 `training_coverage.csv`。全部配置、日志、随机种子、代码/数据哈希、最终权重与候选清单均保留。

## 冻结前追加的长输入对照

首四组开发结果显示短输入总体较弱，于是登记四组保持 288 步输入的变换/损失对照：log-MSE、sqrt-pinball、asinh-pinball、对数分位数加五指标辅助损失。记录在 `phase2_amendment.json`，属于基于开发结果的自适应探索。没有使用本轮重复历史结果。

在 freeze 之前执行：

```bash
python -m research search --out runs/phase2 --configs configs/phase2_matrix.json
python -m research stability --out runs/main --extra runs/phase2
```

交付的冻结清单还纳入第二阶段的配置及实验 JSON 副本。`continue_phase2.sh` 是含当次进程号的衔接记录，不能在别的会话直接执行；请使用上面的显式命令重跑。

训练期间可以在此目录执行 `python status.py` 查看阶段、已完成配置数与开发排名。该命令只读，不更改训练或选择。
