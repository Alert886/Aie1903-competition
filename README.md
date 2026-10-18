# AIE1903 数据竞赛 · 最新共享版本（2026-10-18）

217小区、5分钟粒度，用1,728行历史预测未来289步。**当前推荐：原强融合＋Toto门控＋轻量历史分布修正**，候选名`distribution_balanced_exclude_none`。原有融合、自建LSTM与全部失败记录继续保留。

本轮相对上一稳定版平均误差再下降 **0.052923%**，**五项平均指标全部改善，5/6区间改善**，单折单项最大退步 **0.116374%**。相对固定目标`objective_equal_average`累计下降 **0.922898%**，尚未达到1%；直接对齐最早Chronos-2＋TimesFM＋时刻修正方案，下降 **3.642409%**。不能把历轮百分比相加。

| 指标 | 本轮相对上一稳定版下降 | 累计相对固定目标下降 |
|---|---:|---:|
| MAE | 0.047980% | 0.700963% |
| RMSE | 0.024235% | 0.335039% |
| MAPE | 0.119427% | 1.546844% |
| M3 | 0.052187% | 1.307215% |
| M6 | 0.020785% | 0.724427% |

六个历史区间已反复曝光并部分重叠，以上属于探索回测，**不是独立盲测、官方综合分或班级名次**。当前标准接受至少四项平均指标改善、总体误差下降、多数区间改善，并限制每折每项退步不超过2%；五项全改善优先。

## 队友先看

1. [本轮结果、机制和复现说明](competition/temporal_round_20261018/README.md)
2. [当前推荐CSV（尚未提交）](competition/temporal_round_20261018/runs/joint_final/distribution_balanced_exclude_none/candidate_official.csv)
3. [已执行教学Notebook](competition/temporal_round_20261018/output/jupyter-notebook/temporal-round-analysis.ipynb)
4. [两组冻结候选的完整结果](competition/temporal_round_20261018/joint_confirmation.json)与[精确汇总](competition/temporal_round_20261018/round_summary.json)
5. [本轮Release](https://github.com/Alert886/Aie1903-competition/releases/tag/competition-temporal-20261018)

CSV SHA256：`b818460a6657a980ff718934998639e5df9f7d1b388c51813be9da7bf2365a1c`。

## 下载并复现最新CSV

需要本私有仓库访问权限，Python3.12或3.13。轻量重放需要NumPy、pandas、SciPy与固定官方数据，无需GPU、PyTorch或预训练权重。

```bash
gh auth login
gh repo clone Alert886/Aie1903-competition
cd Aie1903-competition
python -m venv .venv
```

Windows PowerShell：`.venv\Scripts\Activate.ps1`；Linux/macOS：`source .venv/bin/activate`。

```bash
python -m pip install numpy==2.4.1 pandas==2.3.3 scipy==1.18.1
python scripts/download_competition_data.py
python scripts/download_artifacts.py
python competition/temporal_round_20261018/predict_frozen.py --origin 1728 --output reproduced_latest.csv
```

默认latest共约61MB，自动恢复所需的旧底座和新7份预测缓存。官方数据约3.2MB，按固定revision和SHA核验。回放入口按完整冻结系数重算，再与已审计float64预测逐位核对；正式CSV字节一致。输出路径必须不存在，只支持七个登记起点，不能作为任意新数据的通用预测服务。

没有GitHub CLI时，可在网页下载`competition/artifacts.json`中所有`profile=latest`的ZIP，用重复`--archive`参数交给`download_artifacts.py`。只下载本轮3.36MB增量包不足以恢复旧底座。

## 本轮试了什么

- Toto在15/30/60分钟聚合数据上预测，包含严格原始频率fullprefix与raw576对照。单方向54次拟合没有合格升级。
- 六种历史分布/IQR幅度修正做42次拟合；单方向不足四项改善。再登记54次联合拟合，冻结两组后检查其余三个区间。
- 纯LSTM从随机权重完成45次训练、90个检查点，测试空间正交残差惩罚与同预算各向同性/零正则控制。最佳候选仍比当前最好纯组合差0.653971%（开发区间），不替换纯分支。没有外部模型预测进入其训练或筛选。

首选用过去流量分布轻微调整原预测幅度，保留原预测的时间次序；完整系数见[重放清单](competition/temporal_round_20261018/replay_manifest.json)。**这次新增收益不需要再增加GPU推理模型。** 新增CPU重放20次中位数约0.0564秒，包含读取本轮CSV/缓存，不含旧稳定方案生成成本与首次哈希验证。

四项改善的备选`joint_balanced_exclude_RMSE`加入聚合Toto修正，平均提升0.031607%，4/6区间改善，RMSE均值退步0.000983%，单折单项最大退步0.128109%；保留但不设为默认。参见[备选CSV](competition/temporal_round_20261018/runs/joint_final/joint_balanced_exclude_RMSE/candidate_official.csv)。

## 复算全轮与重新训练

```bash
python -m pip install -r competition/requirements-cpu.txt
python -m pip install -r competition/requirements-notebook.txt
python scripts/download_artifacts.py --profile history
python scripts/verify_share.py --profile history
python scripts/verify_temporal_round.py
```

history包含累计研究资源，体积较大；只取本轮及审计所需旧依赖时，可按catalog选择对应包。本轮研究增量约328MB。Notebook只读记录，可反复执行。审核入口自动解析Windows目录联接或符号链接的真实路径，冻结实验源码保持不变。完整训练和首次结果写入脚本拒绝覆盖旧冻结证据，应在独立副本/新实验目录运行。

- [Toto聚合输入、推理与审计](competition/foundation_temporal_20261018/README.md)
- [历史分布修正及其失败单方向实验](competition/distribution_shape_20261018/README.md)
- [纯LSTM空间正则训练入口](competition/lstm_lowrank_20261018/README.md)
- [上一稳定版Toto门控](competition/foundation_gate_20261018/README.md)

模型训练仍使用隔离环境、固定随机种子与权重revision；预训练权重不随Release上传，按各模型README按需恢复。所有候选均未自动提交比赛。

## 历史研究

| 研究阶段 | 记录 |
|---|---|
| 季节差分、TabICL、SAM/SWA与固定三种子 | [结果与失败原因](competition/structure_round_20261018/README.md) |
| Time-MoE、Sundial分布解码与LSTM增强 | [实验记录](competition/distribution_20261018/README.md) |
| t0、Sundial与受限参数续训 | [实验记录](competition/generalization_20261018/README.md) |
| Toto2.5B、纯LSTM内部组合及分位数决策 | [实验记录](competition/refinement_20261018/README.md) |
| TiRex-2、Toto-2、Moirai-2、Granite及门控 | [实验记录](competition/innovation_20261018/README.md) |

历史文件中的“最新/默认”是当时状态；以本README和`competition/artifacts.json`为当前版本依据。最初工程在`competition/forecast`，从零LSTM在`competition/lstm_scratch`及后续纯模型目录。
