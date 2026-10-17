# AIE1903 数据竞赛 · 最新共享版本（2026-10-18）

217 小区、5 分钟粒度，用1,728行历史预测未来289步。**最新推荐：Toto-2预测流量门控融合**（`load1000000_all_exclude_M6`）。在原方案上新增一个有实际贡献的模型，保留原融合和自建LSTM。

相对上一版 `objective_equal_average`，六个历史区间五项平均相对误差再下降 **0.870623%**，五项均值全改善、**5/6区间**整体改善，最差单区间单指标退步 **1.625760%**，达到保留标准。直接相对最初同起点复现的Chronos-2＋TimesFM＋时刻修正累计下降 **3.592024%**，不能把历轮百分比相加。

| 指标 | 相对上一版误差下降 |
|---|---:|
| MAE | 0.653298% |
| RMSE | 0.311815% |
| MAPE | 1.428798% |
| M3 | 1.255431% |
| M6 | 0.703774% |

DEV三折改善1.110182%，冻结后另外三折改善0.631065%。这些区间已经反复用于研究且重叠；门控是在看到前一固定融合失败后另行登记的探索，**不属于独立盲测**。隐藏测试成绩和班级名次未知，平均误差降幅不是官方综合分。本轮接近但尚未达到再降1%的进取目标。

## 最新研究：季节差分、TabICL 与 LSTM 训练

按“至少四项平均指标改善、整体误差下降、多数区间改善”继续筛选。完成季节差分专家、TabICL及同特征树模型、SAM/EMA/轨迹权重平均，以及固定三种子LSTM复核。**本轮没有通过完整门槛的新方案，默认推荐不变。**

树模型融合开发阶段最多改善0.104666%，六区间反而退步0.023532%，仅一项平均指标改善；另一个开发五项都改善的固定提案，六区间仅改善0.002353%，只有两项改善。差分融合六区间改善0.018848%，但只有三项改善。三种子新LSTM仍比最佳纯组合差0.341564%，不升级。优化器额外保护线之外的实际四/五项改善提案也单独冻结检验，保留原始失败记录，没有重新拟合。

- [本轮简明结果](competition/structure_round_20261018/RESULTS.md)与[复现说明](competition/structure_round_20261018/README.md)
- [已执行教学Notebook](competition/structure_round_20261018/output/jupyter-notebook/structure-review.ipynb)
- [完整指标与审计来源](competition/structure_round_20261018/round_summary.json)
- [本轮研究资源Release](https://github.com/Alert886/Aie1903-competition/releases/tag/competition-structures-20261018)

新增资源属于可选history；默认latest和CSV回放入口保持不变。这些区间已反复曝光，本轮是探索性历史回测。

## 上一批研究：新专家、分布解码与纯 LSTM 增强

本轮测试 Time-MoE 两个规模共8个专家、Sundial两类风险解码、有界负系数校正，以及36个纯LSTM增强候选。四条融合分支各含48项拟合与6项匹配校准控制。**均未达到升级门槛，默认推荐不变。**

接受四项平均指标改善，并允许第五项有限退步。Sundial首个校正候选开发阶段改善0.331377%，六折仅改善0.026448%，只有2项指标和3/6区间变好；没有依据开发收益升级。纯LSTM最佳增强仍比既有最佳纯组合差0.786893%；部分增强优于匹配控制，但未超过最佳模型。

- [本轮结果、原因与复现](competition/distribution_20261018/README.md)
- [已执行教学Notebook](competition/distribution_20261018/output/jupyter-notebook/distribution-review.ipynb)
- [精确汇总与独立审计](competition/distribution_20261018/round_summary.json)
- [本轮研究资源Release](https://github.com/Alert886/Aie1903-competition/releases/tag/competition-distribution-20261018)

新资源仅在可选history中；失败候选CSV不会替换默认CSV。相对固定目标再降1%尚未实现。默认latest约58MB及CPU回放命令不变。

## 上一批研究：t0、Sundial 与 LSTM 泛化对照

接受至少四项平均指标改善、整体平均误差下降、多数区间改善，第五项允许有限退步。新一轮完成 t0-gamma 的30项拟合与控制、Sundial的54项拟合与控制，以及18个LSTM受限参数续训候选，**均未通过开发筛选，默认预测不变**。没有运行这些失败候选的后续区间，也没有生成新提交。

冻结LSTM预测头比匹配的全参数续训改善约3.26%–8.67%，但仍未稳定胜过原有纯模型；Sundial的新增专家权重全部为零。失败结果、固定种子、数值兼容修订与独立审计均已保留。

- [本轮说明与运行入口](competition/generalization_20261018/README.md)
- [已执行的教学Notebook](competition/generalization_20261018/output/jupyter-notebook/generalization-review.ipynb)
- [本轮增量研究资源](https://github.com/Alert886/Aie1903-competition/releases/tag/competition-generalization-20261018)

新资源仅属于可选history；默认latest约58MB及CSV回放命令保持不变。

## 上一批研究：稳定融合保留，纯模型组合有小幅进步

后续有限试验已完成：区间宽度门控、纯LSTM重建预训练、纯分支增量迁移、分位数决策以及Toto2.5B规模对照。**默认推荐仍是上面的0.870623%方案。** 另有相对原目标下降0.985365%的研究候选，但相对当前发布版仅两项指标改善，未达到四项改善要求；没有把它四舍五入称为达到1%。

纯LSTM内部75/25组合相对旧pure9改善 **0.275877%**，四项均值改善、4/6区间改善；MAPE均值退步0.192489%。它仍比当前强融合差6.12637%，所以只保留为纯模型支路候选。新遮挡重建训练未胜过旧pure9；Toto2.5B也未通过DEV筛选。所有失败结果均保留，没有修改旧冻结目录或自动提交比赛。

- [本次报告与复现说明](competition/refinement_20261018/README.md)
- [本次已执行分析Notebook](competition/refinement_20261018/output/jupyter-notebook/refinement-review.ipynb)
- [纯LSTM候选及训练说明](competition/lstm_refine_20261018/README.md)
- [本次增量研究资源Release](https://github.com/Alert886/Aie1903-competition/releases/tag/competition-refinement-20261018)

恢复history资源后，可运行 `python competition/refinement_20261018/build_report.py` 查看本次完整结果。最新默认CSV的下载与回放命令不变。

## 队友先看当前推荐

1. [最新模型说明与精确配方](competition/foundation_gate_20261018/README.md)
2. [最新候选CSV（含timestamp，尚未提交）](competition/foundation_gate_20261018/runs/final/load1000000_all_exclude_M6/candidate_official.csv)
3. [本轮完整分析Notebook（已执行）](competition/innovation_20261018/output/jupyter-notebook/open-models-review.ipynb)
4. [冻结后的逐折结果](competition/foundation_gate_20261018/runs/confirmation.json)与[完整本轮说明](competition/innovation_20261018/README.md)
5. [资源Release](https://github.com/Alert886/Aie1903-competition/releases/tag/competition-open-models-20261018)

## 下载后先复现最新CSV（CPU，无需大模型权重）

需要获得本私有仓库访问权限。Python3.12/3.13；重放入口仅依赖NumPy与标准库，不需要GPU、PyTorch或训练数据。

```bash
gh auth login
gh repo clone Alert886/Aie1903-competition
cd Aie1903-competition
python -m venv .venv
```

Windows PowerShell：`.venv\Scripts\Activate.ps1`；Linux/macOS：`source .venv/bin/activate`。

```bash
python -m pip install numpy==2.4.1
python scripts/download_artifacts.py
python competition/foundation_gate_20261018/predict_frozen.py --origin 1728 --output reproduced_latest_toto_gate.csv
```

默认latest约58MB，自动恢复上版精简包和本轮新增精简包；大权重及完整失败实验不在默认下载中。入口逐文件验证SHA256、按冻结公式重算，然后核对已保存float64预测；不是直接复制CSV。输出必须尚不存在，支持登记的七个起点，不能用作任意新数据通用服务。

没有GitHub CLI时，在网页手动下载本轮latest包及旧Release的 `competition-latest-objective-20261013.zip`，使用重复 `--archive` 参数同时传入这两个ZIP，文件名和哈希必须匹配 `competition/artifacts.json`。

## 模型做了什么

设上一版预测为b，新增Toto联合中位数预测为q，最终约为：

`p = 1.0032131*b + 0.5434514 * b/(b+1,000,000) * (q-b)`

实际代码保存完整系数。流量门控只看已有预测b：b=10万时，新模型修正权重约4.94%；b=100万时约27.17%。因此保留Toto对较大流量的帮助，同时限制它扰动低流量百分比误差。没有利用未来真实流量门控。

本轮完整试验TiRex-2、Toto-2、Moirai-2、Granite PatchTST-FM-r2四家，共102个分位专家。简单联合仅改善0.089%，且不够稳定；后续30个固定门控配置找到当前方案。其他新家族没有有效贡献，不强行加入。纯自建分支新增的闭式回归与轨迹检索未胜过既有LSTM，**纯LSTM未升级**，也没有用预训练预测训练它。

新增Toto部分在同一5090上完整217×289预测，预热后20次中位数约0.328秒；这是新增组件耗时，不包括旧融合方案生成成本。详细记录在 [测速JSON](competition/innovation_20261018/toto_marginal_benchmark.json)，原始预训练成本未知。

## 深入复算与全部历史（可选，数GB）

```bash
python -m pip install -r competition/requirements-cpu.txt
python -m pip install -r competition/requirements-notebook.txt
python scripts/download_competition_data.py
python scripts/download_artifacts.py --profile history
python scripts/verify_share.py --profile history
python competition/innovation_20261018/build_report.py
```

官方数据按固定版本下载与核验。history包含旧包和本轮历史增量，权重/缓存逐文件校验；遇到已有不同文件会拒绝覆盖。模型重新推理请看各家README：依赖采用隔离环境、固定开源权重revision；原始预训练权重按需另行下载，不上传至本仓库。

本轮主要目录：`foundation_gate_20261018`是最终推荐；`innovation_20261018`是统一协议、联合实验和教学报告；其余四个foundation目录是各模型原始预测；`lstm_innovation_20261018`和`fusion_innovation_20261018`保留失败实验。上版仍在 `accuracy_seed_next`，最初代码在 `forecast`，从零LSTM在 `lstm_scratch`及后续lstm目录。

冻结源码保留原字节，`.gitattributes`禁止换行转换。新研究使用新目录，不能覆盖历史冻结文件。比赛提交不自动执行。

原课程内容见 [LECTURE1.md](LECTURE1.md)，根目录requirements.txt仍属于课程旧任务。
