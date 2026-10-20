# 校准轮与 2026-10-19 后续：结果

**新默认是 `calibration_loadshape_20261018` 的 `load_shape_balanced_exclude_MAE`。** 相对固定目标 `accuracy_seed_next/runs/objective_blend/equal_average`，六窗口五指标平均相对误差下降 **0.934%**，五项都改善；相对上一默认只再下降 **0.011%**。**1% 的目标没有达成。** 结果都是在六个已曝光、互相重叠的历史窗口上做的探索回测，不是盲测，也没有提交比赛。

正式文件：`calibration_loadshape_20261018/runs/final/load_shape_balanced_exclude_MAE/candidate_official.csv`，289 行 × 218 列，SHA256 `c23b6bcfea2d84468f516f69f16dc266e9e6e7cb521c41437994e05b08c04e57`。

## 全局冻结后的确认

确认之前，`global_frozen.json` 已锁定四个分支的协议、冻结记录、审计和确认脚本的哈希，并固定了候选排名。确认窗口只在这之后读取一次，没有再改任何参数。

| 排名 | 候选 | 相对上一默认 | 改善指标 | 改善窗口 | 最差单项退步 | 相对固定目标 | 结果 |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | `load_shape_balanced_exclude_MAE` | +0.0112% | 4/5 | 5/6 | 0.076% | +0.934% | 采纳 |
| 2 | `global_shape_balanced_exclude_MAPE` | +0.0045% | 5/5 | 5/6 | 0.015% | +0.927% | 通过，排名靠后 |
| 3 | `raw_ma3_balanced_exclude_M6`（Toto 平滑输入） | −0.0017% | 2/5 | 3/6 | 0.043% | +0.921% | 未通过 |

采纳方案相对上一默认，MAE、RMSE、M3、M6 分别改善 0.038%、0.014%、0.020%、0.005%，MAPE 退步 0.020%。按冻结排名先看五项全改善的候选，两个 loadshape 候选都是五项开发改善，所以由固定目标的开发收益排序决定；第 2 名虽然确认时五项全改善，规则不允许按确认结果改选。

另外两个分支已在开发阶段空冻结：重复应用分布修正（`calibration_continuation_20261018`），以及纯 LSTM normal 成员替换（`lstm_member_swap_20261018`）。

## 2026-10-19 新增尝试（都没有通过门槛）

| 目录 | 内容 | 结论 |
|---|---|---|
| `lstm_phase_gate_20261019` | 纯 LSTM 峰谷相位位移，训练前诊断 | 真值缩放上限 4.15%，真值位移只有 1.71%，历史位移让五项全变差，未训练 |
| `fusion_unroll_20261019` | 拆回 6 个原生专家、单层重拟合 | 开发窗口比上一默认差 1.62%，约束不可行，空冻结 |
| `fusion_phase_20261019` | 融合默认方案的峰谷位移诊断 | 历史估计方向与真值一致率 53%，停止 |

按近期可靠性调整专家权重这一条，没有可用的已兑现窗口：Toto、LSTM 和树模型只有七个登记起点的缓存，576 之前没有完整走完的预测，所以没有执行。

## 复算

在 `competition` 目录、恢复历史缓存后运行：

```bash
python calibration_loadshape_20261018/verify.py audit_final --check
python calibration_round_20261018/global_freeze.py decide   # 已有 decision.json 时拒绝覆盖，需在独立副本运行
```
