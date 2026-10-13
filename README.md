# AIE1903 数据竞赛 · 最新小组共享版本

217 小区、5 分钟粒度，用 1,728 行训练历史预测未来 289 步。保留原始融合、自建 LSTM、中间实验和失败记录。

**最新候选：objective_equal_average。** 六个历史区间的五指标平均相对误差比上一版再下降 **0.240366%**；相对最早按相同起点复现的 Chronos-2＋TimesFM＋时刻修正方案，累计下降 **2.756073%**。这是直接重算，不能把历轮百分比相加。

| 指标 | 相对上一版误差下降 |
|---|---:|
| MAE | 0.116767% |
| RMSE | 0.352217% |
| MAPE | 0.356937% |
| M3 | 0.050996% |
| M6 | 0.324911% |

五项均值全部改善，6/6 区间的平均误差改善；单区间单指标最大退步为 0.584561%。这些区间重叠且已多轮用于调参。最终等权平均还是在看到复核结果后提出的**一次探索实验**，不属于独立验证；隐藏测试与班级名次未知。平均误差降幅也不是官方综合分。

## 队友先看这些

- [本轮实验说明与运行边界](competition/accuracy_seed_next/README.md)
- [已执行的教学 Notebook](competition/accuracy_seed_next/output/jupyter-notebook/seed-regime-review.ipynb)
- [最终对比表](competition/accuracy_seed_next/delivery_comparison.csv)
- [最终候选 CSV](competition/accuracy_seed_next/runs/objective_blend/equal_average/candidate.csv)
- [完整结果与输入哈希](competition/accuracy_seed_next/delivery_selection.json)
- [复核后探索协议](competition/accuracy_seed_next/objective_blend_protocol.json)
- [自建 LSTM 的实验和失败分析](competition/lstm_shapelevel_next/README.md)
- [最新资源 Release](https://github.com/Alert886/Aie1903-competition/releases/tag/competition-objective-20261013)

本轮比较了18种纯 LSTM 设置（各4个步数检查点）、48种状态门控、28种多种子权重策略、24种联合设置，最后追加一个固定50/50平均。纯 LSTM 从随机权重训练，未用外部预测训练；它的两个新候选相对原最佳纯模型退步约1.08%和1.68%，因此纯模型没有升级。最终收益来自互补融合，不是纯 LSTM 单独胜过预训练模型。

## 下载后运行最新预测（CPU 即可）

需要有本私有仓库权限的 GitHub 账号。Python 3.13 已验证。根目录 `requirements.txt` 仍用于旧 Lecture 1。

```bash
gh auth login
gh repo clone Alert886/Aie1903-competition
cd Aie1903-competition
python -m venv .venv
```

Windows PowerShell：`.venv\Scripts\Activate.ps1`；Linux/macOS：`source .venv/bin/activate`。

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r competition/requirements-cpu.txt
python scripts/download_competition_data.py
python scripts/download_artifacts.py
python scripts/verify_share.py
python competition/accuracy_seed_next/predict_frozen.py --origin 1728 --output reproduced_latest_candidate.csv
```

默认只下载约 **39 MB** 的最新资源包，包含重建所需预测缓存及两个新纯 LSTM 的全量训练三种子权重。预测入口按冻结配方重建最终混合，不重新训练，也不下载大型基础模型。数据从官方固定版本下载并核对 SHA-256。

输出文件必须尚不存在。该入口支持登记的七个起点，不能直接当作任意新数据的通用预测服务。跨平台浮点结果按登记容差验证，CSV 字节可能不同。

没有 `gh` 时，在登录 GitHub 后手动下载最新 Release 的 `competition-latest-objective-20261013.zip`，然后执行：

```bash
python scripts/download_artifacts.py --archive /path/to/competition-latest-objective-20261013.zip
```

查看或执行 Notebook 可额外安装：`python -m pip install -r competition/requirements-notebook.txt`。Notebook 本身已经保存执行结果。

## 完整历史复现（可选，数 GB）

```bash
python scripts/download_artifacts.py --profile history
python scripts/verify_share.py --profile history
```

该模式还会下载旧 Release 和本次历史增量分卷，恢复所有已共享实验的权重与缓存；每个包、每个文件都会核对哈希，不覆盖内容不同的本地文件。各实验目录的 `package.py verify`、重新训练和深入消融分析需要完整历史资源；默认的39 MB包只保证最新混合重建与结果 Notebook。

冻结源码保留原字节，`.gitattributes` 禁止换行转换。新实验请使用新目录；不要覆盖历史冻结文件。GPU 重新训练可能有数值漂移，固定权重重载另行核验。原始预训练权重、虚拟环境、连接凭据和重复压缩包不上传。

## 主要目录

| 目录 | 用途 |
|---|---|
| `competition/accuracy_seed_next/` | 最新多种子、联合融合、最终候选及后验探索记录 |
| `competition/fusion_regime_next/` | 历史状态门控融合与匹配控制 |
| `competition/lstm_shapelevel_next/` | 日内形状/流量水平分解的纯 LSTM |
| `competition/accuracy_shape_next/` | 本轮直接对比的上一版固定方案 |
| 其他 `competition/*next/`、`*balanced/` 等 | 中间各轮代码、配置、实验记录与失败结论 |
| `competition/lstm_scratch/` | 基础 LSTM、数据检查与统一指标 |
| `competition/forecast/` | 最初开源模型融合方案与引用 |
| `scripts/` | 数据/资源下载和完整性核对 |
| `src/`、`notebooks/`、`reports/` | 原 Lecture 1，保持原用途 |

[之前共享版本的说明](FRONTIER_README_20261013.md)和[原 Lecture 1](LECTURE1.md)保留。全部输入、资源包与文件清单见 `competition/artifacts.json`、`competition/sharing_manifest.json`。

官方数据：[competition-data](https://github.com/AIE1903-DataCompetition-26AY/competition-data)。论文和开源来源随各实验目录保存。小组需理解实现、核查结果、补充个人贡献，并遵守课程要求。比赛没有自动提交。
