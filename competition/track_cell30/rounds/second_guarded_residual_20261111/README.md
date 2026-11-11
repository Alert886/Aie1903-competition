# Second Guarded 有界残差实验（2026-11-11）

固定正式底座为 `CELL30_20261108_SECOND_GUARDED.csv`，SHA256 为 `22c197a4ec2404bfd94e8bd6fd55cdebe80af8bf792f45ffcb9daa3debb08862`。官网原分及全部可见历史记录见 `competition/official_history_20261111/`。本目录尚未产出合格正式候选，也未消耗本轮授权的官网提交次数。

## 更新后的执行规则

每次优化完成后，由三名独立审查员分别检查过拟合、数据失真、开发集泄露。只有性能门槛与三项审查都通过，才计为一次有效提升。失败试验记录并保持原底座。累计五次有效提升后，三位审查员再联合复核，随后才执行本轮授权的一次官网提交。

最终目标是同一份官网文件的五项成绩分别相对 Second Guarded 下降至少 5%，不是加权平均下降 5%，也不拼接不同文件的最优分项。五个阈值依次为 `398496.89501 / 820786.235925 / 31.655045 / 28.489645 / 24.276015`。

## 五个尝试的结果

下表是复用历史窗口 1439 上相对 **weekday-only 概率分档代理**的误差下降百分比，正数表示改善。它不是相对 Second Guarded 的官网改善。

| 尝试 | 方法 | MAE | RMSE | MAPE | ≥30万 | ≥100万 | 结论 |
|---|---|---:|---:|---:|---:|---:|---|
| 01 | 共享时刻与流量校准 | 0.017083 | 0.015528 | 0.106175 | -0.015392 | 0.014509 | 掩码项退步，拒绝 |
| 02 | 新增受保护神经教师 | 0 | 0 | 0 | 0 | 0 | 最优权重为零，拒绝 |
| 03 | 教师分档与方向门控 | 0 | 0 | 0 | 0 | 0 | 最优权重为零，拒绝 |
| 04 | 强分位数与夜峰微移 | 0.003973 | 0.000323 | 0.006254 | 0.000053 | 0.003900 | 低于预设门槛且旧代理退步，拒绝 |
| 05 | 多代理联合校准与平滑 | 0.043375 | 0.039745 | 0.132617 | -0.002923 | 0.033764 | 掩码项退步，拒绝 |

目前为 **5 次尝试、0 次有效提升**。不能把训练结束、零解，或很小且不稳定的改善计入“五次有效提升”。官网五项各提升 5% 尚未验证。

Trial02/03 的零解已由独立审查员用解析梯度、有限差分和线性规划复核：当前非负方向空间中不存在同时改善全部拟合风险的非零组合。不是训练中断或求解器漏走。继续在相同弱教师上细分并不能提供可靠收益证据。

Trial04 有一项明确勘误：银行的分位水平是 `0.1,...,0.9`，索引 2 实际是 **q30**，该冻结试验源码与计划误写为 q25。保留原源码、摘要和数值结果以供核查，审查记录明确这一描述错误；该试验不获接受。后续算法不能沿用错误的分位名称。

## 数据隔离与证据范围

- 新残差的参数拟合使用 861、1150 的工作日真值。1439 在多轮研究中早已检查过，只是复用历史回归诊断，不是新独立测试。
- 精确 Second Guarded 的三个历史起点预测没有公开回放，故主拟合使用纯工作日概率代理，旧 Frozen/R65/R81/R83 为固定压力测试产物。不能把代理收益改称 Second Guarded 的历史或官网收益。
- 新教师在三个域同步屏蔽 Sunday 04–08、10–14、16–24 及前后循环各 60 分钟。只保留 01–03 的 24 个点；1728 正式输入也保持相同可见范围。固定 520 步、种子 1903/42，无开发集选 checkpoint。保护标签与 cutoff 后数据的极端值变异测试通过。
- 保障限定为：保护区标签未进入新增模块的训练、特征、归一化、选型和评分。整表源数据一致性检查会读入原 CSV；固定旧模型也可能已使用全 Sunday。不能宣称全系统从未见过 Sunday 开发集。
- Frozen 精确重建会读取旧 train 和固定参数，并校验其旧锁定分数。这是继承产物复现；后续拟合应直接使用已验证的固定预测缓存，避免在拟合阶段调用会计算诊断分数的整包验证函数。

## 复现

原始数据、工作日银行和上游代码路径沿用仓库布局。Frozen 回放包来自原 release `cell30-frozen-overall-20261106`，解压到 `references/frozen/`。Python 环境、代码与输入身份见各 selection JSON，GPU训练环境见 `teacher_trained/environment.json`。

四个受保护训练输入包和十六份教师预测（约 104 MB）作为 `second_guarded_residual_research_20261111.tar.gz` 放在 [本轮研究 Release](https://github.com/Alert886/Aie1903-competition/releases/tag/cell30-second-guarded-residual-research-20261111)。解压到本目录。该附件包含复验所需的原始冻结 NPZ，仓库保留代码、元数据、较小的代理与结果数组。

```powershell
py -3 residual.py prepare
py -3 residual.py select
py -3 residual.py evaluate
py -3 prepare_teacher.py
```

教师在原服务器的 `/root/aie1903/second_guarded_residual_20261111/` 中保留。复现训练使用仓库已有 worker，固定步数，无新增依赖：

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 /opt/aie-train/bin/python ../weekend_transfer_20261111/train_gpu.py --input teacher_inputs --output teacher_trained --steps 520
```

之后分别运行 `teacher_residual.py`、`gated_teacher.py`、`peak_residual.py`、`calibration_stability.py` 的 `select` 和 `evaluate`。脚本拒绝覆盖已冻结 selection；在新的输出副本中执行。结果与三角色审查分别保存为 `trialNN_evaluation.json` 和 `trialNN_reviews.json`。
