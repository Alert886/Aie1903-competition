# AIE1903 数据竞赛 · 最新共享版本（2026-10-22）

**本轮创新机制研究已完成，推荐模型保持不变。** 新增完整可逆 PCA 坐标、保总量份额预测、联合修正及纯 LSTM 信息瓶颈实验，共 60 次融合拟合、15 份新原生预测、18 次随机初始化 LSTM 训练和 36 份权重检查，均未通过保留门槛。

融合最好非零对照平均改善 0.005603%，仅三项指标、1/3 开发区间改善。纯 LSTM 信息瓶颈 250 步比匹配噪声对照改善 0.505546%，但仍比当前纯冠军差 0.384845%，不能算升级。新增保留收益 **0%**；下面 **1.011785%** 是此前已达到的累计收益，不重复计入。

**进展更新（2026-10-21，上传账号 modao-creator；含 20261023 对比 matched_mean，未超过推荐模型）**：已将 `model_round_20261020/21/22` 实验归档并入 `main`（仅追加目录与[备注](competition/MODEL_ROUNDS_20261021_NOTES.md)）。CUDA 门控/Timer-S1 等均未过闸，**默认 CSV 与既有训练产物未改动**。

先看[本轮机制与失败分析](competition/representation_round_20261022/README.md)、[已执行 Notebook](competition/representation_round_20261022/representation_results.ipynb)、[汇总审计](competition/representation_round_20261022/final_audit.json)和[研究附件 Release](https://github.com/Alert886/Aie1903-competition/releases/tag/competition-representation-20261022)。此前[2026-10-20 研究记录](competition/mechanism_round_20261020/README.md)继续保留。推荐模型和默认 latest 下载资源不变。

217 个小区、5 分钟粒度，用 1,728 行历史预测未来 289 步。当前推荐为 **原强融合＋固定三种子随机小区分组修正**，候选名 `matched_mean_exclude_M6`。

**相对旧固定基准 `objective_equal_average`，六区间五指标平均相对误差累计下降 1.011785%，达到累计 1% 目标。** 五项平均指标全部改善，6/6 区间综合误差下降。相对上一轮开始的 load-shape 版本再改善 0.079021%，四项指标改善、4/6 区间改善，M6 均值退步 0.184454%。

| 指标 | 相对旧固定基准改善 | 相对 load-shape 参照改善 |
|---|---:|---:|
| MAE | 0.753928% | 0.015725% |
| RMSE | 0.436519% | 0.088538% |
| MAPE | 1.831365% | 0.308747% |
| M3 | 1.491092% | 0.166547% |
| M6 | 0.546020% | -0.184454% |

正数表示误差下降。累计结果直接平均 30 个“新误差/旧基准误差”比值，不能把历轮百分比相加。相对旧基准最差单折单项退步 1.610088%，相对 load-shape 参照为 0.266234%，均满足 2% 护栏。

这些历史区间重叠且已反复用于研究，**不是独立盲测、官方综合分或班级排名**。尚未自动提交比赛。

## 队友先看

1. [模型、结果、失败实验和运行说明](competition/innovation_round_20261020/README.md)
2. [当前推荐 CSV](competition/foundation_subspace_20261020/runs/final/matched_mean_exclude_M6/candidate_official.csv)
3. [已执行教学 Notebook](competition/innovation_round_20261020/innovation_results.ipynb)
4. [独立最终审计](competition/innovation_round_20261020/final_audit.json)与[冻结顺序](competition/innovation_round_20261020/global_frozen.json)
5. [纯 LSTM 独立分支](competition/lstm_paired_sampling_20261020/README.md)
6. [推荐模型 Release](https://github.com/Alert886/Aie1903-competition/releases/tag/competition-innovation-20261020)

正式 CSV 为 289 行、217 个预测列和时间戳列；SHA256：
`43711dc459e0a6ce88a0d4bc5040ad003f4ea8565349f1822056c323538a8d6b`。

## 下载并复现最新结果

需要本私有仓库访问权限，推荐 Python 3.13。CPU 重放只需 NumPy 和 pandas，无需 GPU、训练数据或预训练权重。

```bash
gh auth login
gh repo clone Alert886/Aie1903-competition
cd Aie1903-competition
python -m venv .venv
```

Windows PowerShell：`.venv\Scripts\Activate.ps1`；Linux/macOS：`source .venv/bin/activate`。

```bash
python -m pip install numpy==2.4.1 pandas==2.3.3
python scripts/download_artifacts.py --profile latest
python competition/innovation_round_20261020/predict_frozen.py --verify-only
python competition/innovation_round_20261020/predict_frozen.py --output reproduced_latest.csv
```

下载器按 SHA256 恢复所有 `latest` 包。重放入口使用已保存的原生模型输出、原融合基准和冻结系数，逐位核对七个登记起点的 float64 预测。输出路径必须不存在；这不是任意新数据的通用推理接口。

没有 GitHub CLI 时，可手动下载 `competition/artifacts.json` 中所有 `profile=latest` 的 ZIP，再用重复 `--archive` 参数交给下载器。只下载本轮增量包不等于恢复所有历史依赖。

## 模型做了什么

新机制固定使用三个随机种子。每次保留历史 Ward 四组的大小、打乱小区成员，让冻结 Toto 在不同分组内进行变量注意力；三次预测等权平均，再与联合推理之差作有界融合。分组只读取预测起点之前的数据。最终 alpha=0.6、calibration=-0.005，来自开发阶段，确认后没有调整。

这属于已有随机子空间思想与模型分组接口的任务适配，不宣称发明新的基础模型。原强融合、自建 LSTM 和历史候选全部保留。

上一轮还检验了历史残差检索、PIT 分布校准、Ward 分组、LSTM 跨起点一致性、采样差分迁移。未通过门槛的方案没有混入最终候选。普通 IID 采样的纯 LSTM 组合六折改善 0.056391%，四指标、4/6 区间改善；它是独立纯模型升级，不能加到融合的改善百分比上。

原生推理新增了固定模型调用；本轮没有完整重新测量原融合全链路的端到端速度。CPU 结果重放耗时不代表模型从头推理耗时。

## 复算、分析与重新训练

```bash
python scripts/download_competition_data.py
python scripts/download_artifacts.py --profile history
python -m pip install numpy==2.4.1 pandas==2.3.3 scipy==1.18.1 nbformat nbclient ipykernel
python scripts/verify_share.py --profile history
```

完整审计的既有 JSON 不应覆盖。需要重新执行训练、确认或审计时，在独立工程副本运行各分支 README 的命令；保留原冻结结果用于比较。

- [服务器环境恢复与固定权重说明](competition/fusion_recovery_20261020/README.md)
- [随机分组主方案](competition/foundation_subspace_20261020/README.md)
- [LSTM 一致性失败及对照](competition/lstm_origin_consistency_20261020/README.md)
- [PIT 抽样平均失败记录](competition/fusion_pit_bagging_20261020/README.md)

Release 保留本地已有的历史实验资源；较早失败实验并非全部训练权重都已恢复，不能承诺每项旧试验均可逐位从头复现。本轮原生缓存、纯 LSTM 新训练权重、协议、哈希和审计记录完整保存。外部预训练权重不重新分发，按固定来源和版本恢复。

## 模型引入轮（独立分支 model-rounds-20261021）

详见独立分支 `model-rounds-20261021` 与 [Release](https://github.com/Alert886/Aie1903-competition/releases/tag/competition-model-rounds-20261021)。备注：`competition/MODEL_ROUNDS_20261021_NOTES.md`。默认 CSV 未升级。
