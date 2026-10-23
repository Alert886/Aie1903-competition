# 季节修正候选的恢复与独立审计

这是对仓库中 `model_round_20261024` 已有固定候选的恢复，不是本轮新发现的算法。原配方、系数和时刻相位均保留，没有重新搜索。本次补齐历史预测、独立复算和可移植的 CPU 重放入口。

相对上一版 `matched_mean_exclude_M6`，六个历史区间、五项误差比值的平均值下降 **0.039798%**。五项平均指标改善，4/6 区间综合误差下降，最差单折单项退步 **0.121154%**，通过“至少四项、大部分区间、单项退步不超过 2%”的门槛。

| 指标 | 相对上一版改善 |
|---|---:|
| MAE | 0.014731% |
| RMSE | 0.032363% |
| MAPE | 0.064205% |
| M3：真实流量 ≥ 30 万的 MAPE | 0.038023% |
| M6：真实流量 ≥ 100 万的 MAPE | 0.049670% |

| 预测起点（行号） | 五项平均改善 |
|---|---:|
| 576 | 0.062939% |
| 720 | 0.146037% |
| 864 | -0.015595% |
| 1008 | 0.004121% |
| 1152 | 0.084502% |
| 1439 | -0.043214% |

正数表示误差下降。相对最早固定基准 `objective_equal_average` 的累计改善为 **1.050527%**，从 30 个误差比值直接重算，不能把历轮百分比相加。当前“相对研究起点再超过 1%”的目标尚未完成，其固定起点仍是 `matched_mean_exclude_M6`。

## 模型直觉与边界

在原强融合预测上，挑选预测总流量较高、处于预定峰值时段的位置，轻微靠近过去同一钟点的几何平均，再整体乘以 0.999。

设原预测为 B，历史同钟点几何平均为 S，时段门控为 g，则：

`prediction = 0.999 × expm1(log1p(B) + 0.08 × g × (log1p(S) − log1p(B)))`

`g` 由两个高斯时间权重及“原预测全网均值至少达到本次预测的中位数”组成，不使用未来真实流量。第 289 点与第 1 点使用同一组已知同钟点历史。

原程序按行号定义名义 10 点与 19 点峰值，但数据起始时刻为 23:00，实际对应 9 点与 18 点。审计保留这一相位，没有看完分数后改成别的时间。

所有六个历史区间已反复用于研究并存在重叠；这不是独立盲测、官方综合分或班级排名。旧档案缺少历史基准的 `.npy` 文件，无法证明那些旧数组逐字节相同；正式基准 CSV 哈希完全一致，使用当前已登记基准能够精确复现旧报告分数。新生成的正式候选 CSV 也与旧档案逐字节一致。

## 队友先看与运行

1. 本说明、`parent_verification.json`：结果和独立检查。
2. `audit_result.json`、`registration.json`：来源、固定配方及证据边界。
3. `results.ipynb`：已执行的简短分析。
4. `runs/candidate_official.csv`：289 行、时间戳加 217 列，未自动提交比赛。

在仓库根目录运行：

```bash
python -m pip install numpy==2.4.1 pandas==2.3.3
python scripts/download_artifacts.py --profile latest
python competition/legacy_round24_audit_20261023/predict_frozen.py --verify-only
python competition/legacy_round24_audit_20261023/predict_frozen.py --output reproduced_latest.csv
```

重放会核验七个起点的输入哈希及预测逐元素一致性。它只需 CPU 和已保存输入，不是模型从原始数据完整推理的测速，也不接受任意新数据。

若要从原始数据复算历史指标和季节特征：

```bash
python scripts/download_competition_data.py
python scripts/download_artifacts.py --profile history
python competition/legacy_round24_audit_20261023/verify.py
```

`verify.py` 默认只读，不覆盖原证据。`replay.py` 是原始工作区审计记录，包含当时的本机档案位置；共享后请使用上面的可移植入口。`build_replay.py` 只用于首次打包，会拒绝覆盖现有季节输入。

候选 SHA256：`8ea1dac4a6f0e404ca338064db4c043eef0cb66567c4d645a5d9960b8c986e1d`。
