# 从零训练循环模型：论文驱动的扩展实验

这是 `lstm_scratch` 的独立扩展，保留旧实验代码、权重与全部结果。扩展发生在最终历史检验之前，起因是用户要求增加研究维度、模型容量并改善 GPU 吞吐。

## 实验范围

- 原有 32 组标准/改进 LSTM 保留；新增 27 组模块化比较，全部随机初始化。
- 完整残差 LSTM 约 206 万参数，宽深版本约 1,120 万参数。
- 考虑：容量、时间分块、多尺度、趋势/残差、窗口归一化、历史跨小区混合、注意力预测头、矩阵记忆、五种训练目标、正则化、输入遮蔽、批大小及 BF16。
- 单小区共享模型和 MLP/注意力机制的对照分别标记，绝不把 Transformer 称为 LSTM。
- 没有外部训练数据、预训练权重、教师输出或蒸馏。论文与 GitHub 只提供机制参考，具体改动和未采用方向保存在 `research/protocol.py` 及运行后的 `runs/main/protocol.json`。

新增机制不是完整论文复现，也不声称发明新算法。mLSTM 只实现稳定的矩阵记忆机制；RevIN 使用窗口统计与逆变换，未照搬可学习仿射层；FreDF 使用预先固定的频域辅助项。

## 协议与预算

沿用开发起点 720/864/1008、一次性历史检验 1439、正式预测起点 1728，以及完整 289 步、217 列、五项评分。每折只读取起点前的值；标准化、季节基线、跨小区输入也遵守这一边界。

新增配置先训练最多 15 轮，循环模型前四延长至最多 100 轮，耐心 12。最好的两个扩展配置各运行 42/1903/2026 三个种子，同时与原版候选比较单模型和种子平均。最优扩展配置的每个已启用机制都做同设置移除实验，作为解释证据；消融结果不产生未登记的新候选。

结构搜索结束后，对胜出结构本身再登记最多六个精调配置：其余四种损失，以及学习率 1e-4/1e-3。此阶段发生在冻结前，配置写入 `refinement_plan.json` 后才执行；与最初 27 个结构探针分别记录，不把事后选择写成事先固定。`refine_winner.py` 是本轮运行的衔接脚本，含具体进程号；复现时应按记录配置调用 `backtest`，不要原样启动该衔接脚本。

季节残差开启时预测头从零修正开始，关闭时使用框架默认初始化。该项消融反映整个训练配置的差别，不能将差值完全归因于残差公式本身。

整体胜出规则仍为：五指标相对误差均值 < 1、至少三项改善、最差项退步不超过 2%。开发折重叠，不能作独立统计样本。冻结后历史检验只评一次，不能根据其结果再调参。全量训练轮数取开发折最佳轮数中位数。

两个工程共用原工程的 `runs/main/budget.json`，单台 5090 串行，累计上限仍为 48 GPU 小时。采样、前反向、检查点 I/O 等阶段占用按墙钟时间记账，预训练模型历史训练成本未知。

## 如何运行

使用原工程已经验证的 Python/PyTorch 环境，无需再下载任何模型。

```bash
export AIE1903_BASE_PROJECT=/root/aie1903_lstm_20261012
PY=/root/aie1903_lstm_20261012/.venv/bin/python
$PY -m unittest discover -s tests -v
$PY -m research profile --out runs/verification
$PY -m research register --out runs/main
$PY -m research search --out runs/main
$PY -m research stability --out runs/main
$PY -m research freeze --out runs/main
$PY -m research finalize --out runs/main
$PY -m research report --out runs/main
```

`run_research.sh` 是本次服务器运行入口；其中等待的 PID 对应本轮原版稳定性实验，换服务器或另一次运行时应使用上述显式命令。

基础接口也保留：`train`、`backtest`、`predict`、`benchmark`，使用 `--help` 查看参数。`predict` 读取权重中记录的起点，仅生成 NPY；冻结后的 `finalize` 才生成候选 CSV。

本机 Windows 使用 `AIE1903_BASE_PROJECT` 指向同级 `lstm_scratch`，并用支持 PyTorch 的 Python。CPU 可以运行检查和 Notebook，不用于同卡 GPU 成本比较。

## 交付及边界

- `runs/main/protocol.json`：论文/代码来源、27 组配置、协议修订及不采用方向。
- `runs/verification/throughput.json`：相同小 LSTM 下的数据供给速度对照。
- `runs/main/search`、`replicas`、`ablations`：配置、数据/代码哈希、学习曲线和权重。
- `runs/main/frozen.json`：最终选择和训练轮数的冻结证据。
- `runs/main/reports/report.html`、CSV、图表：五指标、容量比较、种子稳定性、消融及成本。
- `runs/main/final_models`、`candidate.csv`：正式全量重训权重和候选文件，不自动提交。

显存使用更多并不自动意味着模型更好。容量与误差曲线、实测吞吐及独立的历史检验，才是判断增加复杂度是否有收益的依据。

## 本轮实际结果

已完成原版 32 组、扩展 27 组及冻结前追加的 6 组精调，另有移除实验和三个种子的重复实验。最终选择为 206 万参数 LSTM 的三个种子平均，单个模型用全部训练数据固定训练 3 轮。

一次性历史检验中，相对同协议复现的 Chronos-2/TimesFM 融合方案，MAE、RMSE、MAPE、M3、M6 分别恶化约 11.84%、13.79%、2.75%、3.75%、7.93%，五项相对误差均值为 1.0801，没有整体胜出。开发折对应均值为 1.0379。主要差距集中在预测前段和高流量峰值，不能简单归因于预测越远越差。

三个种子平均的完整任务推理中位数为 0.04155 秒，对照融合为 2.34046 秒，约快 56.3 倍。全部已记录实验阶段累计占用约 0.816 GPU 小时，未启用第二张卡。预训练模型的历史预训练成本未知。

- 先看 output/jupyter-notebook/research-experiment.ipynb：24 个单元格已在本地完整执行，包含真实结果与学习曲线。
- 直接查看 runs/main/reports/report.html，详细表格均在同目录。
- 最终平均预测为 runs/main/candidate.csv，单种子为 runs/main/candidate_seed42.csv，均未提交。
- 可直接运行的配置在 configs/generated/，最终结构的三个种子配置为 configs/selected_seed*.json。
- 冻结证据在 runs/main/frozen.json，交付检查在 runs/verification/delivery_checks.json。

例如在本项目目录下，用已经安装依赖的 Python 复现一个开发折或加载最终单模型：

    python -m research train --config configs/selected_seed42.json --origin 864 --epochs 100 --out runs/reproduction_seed42
    python -m research predict --checkpoint runs/main/final_models/1728/0/best.pt --out runs/reloaded_seed42.npy

这两个命令须先设置 AIE1903_BASE_PROJECT 指向同级 lstm_scratch；CPU 加载可在 -m research 后加 --device cpu。新运行使用新的输出目录。历史检验已经使用，不应据此继续调参并仍将它称为未见检验。

交付包保留最终历史检验及全量训练权重、全部实验的配置/日志/学习曲线/预测/指标；搜索阶段中间优化器检查点仅保留在服务器。包中不附带 Python 虚拟环境和外部预训练权重，完整复现外部对照需按 lstm_scratch/setup_external.sh 中固定的模型版本准备权重。原有候选文件保持不变。
