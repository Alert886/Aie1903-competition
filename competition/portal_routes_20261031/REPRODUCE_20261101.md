# 新服务器复现实验（2026-11-01）

先看 `PROGRESS_20261101.md`，其中列出官网分数与旧验证结论的修正。两条赛道必须用独立进程启动；不要在同一 Python 进程中切换 `TRACK` 后只 reload 部分模块。

## 数据与历史缓存

私有仓库 Release `portal-history-20261101` 的 `migration_20261101.tar.gz` 保留目前找到的历史代码、数据、提交 CSV 和 Cell30 预测缓存。它不包含旧服务器丢失的 Grid273 逐折预测与训练权重。

建议在仓库外解压该历史归档，再把其中两个项目的 `data` 与 `.npy` 缓存放回相应目录；**当前代码以 Git main 为准，不要用旧归档覆盖新脚本**。`portal_cell30_20261031` 与 `portal_routes_20261031` 必须保持同级。

## 环境

Linux/5090 使用 Python 3.12 和 PyTorch 2.11。新服务器实际依赖记录是 `new_server_environment.lock.txt`。本机 Windows 只用于管理与备份；下面训练命令在 Linux 上执行。

```bash
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python new_server_environment.lock.txt
export AIE_MODELS=/path/to/model-cache
.venv/bin/python foundation_base.py download
```

`AIE_MODELS` 包含两个按原 revision 下载的开源模型，仅用于重建外部模型对照与融合参考。纯自建 LSTM 脚本不读取它们。

## 固定四组训练与曲线

```bash
for TRACK in cell30 grid273; do
  export TRACK
  .venv/bin/python generalization_round.py verify
  .venv/bin/python generalization_round.py train
  .venv/bin/python generalization_round.py analyze
done
```

四组为原结构、正则+EMA、多时间尺度损失、扩大隐藏层。每组保存 100/250/500/1000 步预测、权重、训练误差和历史外推指标。`generalization_20261101/registration.json` 固定配置；更改源代码后不能悄悄复用完成标记。初次环境检查曾因 cuDNN 的 eval-mode backward 限制失败，已在实际训练前修复；失败记录保留，未计作完成实验。

## 参考候选重建与融合

```bash
for TRACK in cell30 grid273; do
  export TRACK
  .venv/bin/python recover_reference.py
  .venv/bin/python online_recalibration.py --reference latest
  .venv/bin/python generalization_round.py train --origins 1728
  .venv/bin/python sequential_fusion.py
  .venv/bin/python calendar_shrinkage.py --reference latest
done
```

重建结果必须检查 `reference_recovery_20261101/result.json` 的 `first_csv_replay` 和 `latest_csv_replay`。比较容差是 `rtol=1e-5, atol=1e-4`，不把近似重现称为逐位一致。

`online_recalibration.py` 只拟合三个流量门控系数。`sequential_fusion.py` 对四个 LSTM 修正做带正则的有限权重融合；只读取预测起点之前已可见的误差，不同预测覆盖同一时间戳时平分权重，尚未观测到的预测跨度保持原值。历史四项改善、大部分区间改善、最差折单项退步不超过 2% 才自动导出候选；这个 2% 是本轮采用的保守门槛，不是官方规则。

## 周末支持与随机种子

```bash
TRACK=cell30 .venv/bin/python calendar_lstm_round.py
TRACK=grid273 .venv/bin/python calendar_lstm_round.py
TRACK=cell30 .venv/bin/python generalization_round.py train --arms control larger --seeds 1903 2026
TRACK=cell30 .venv/bin/python stability_report.py
TRACK=grid273 .venv/bin/python generalization_round.py train --arms regularized_ema --seeds 1903 2026
TRACK=grid273 .venv/bin/python stability_report.py
```

周末实验使用匹配的 `early_only` 和 `early_calendar` 两组。两者都采用 144 点输入和更早训练窗口，区别仅为未来已知周末标记。这样能用到部分周日标签，而原来从第 288 行开始的窗口排除了这些目标。公共历史没有完整周六，不能把工作日回测当作周六泛化验证。

Cell30 较大结构 250 步与 Grid273 EMA 250 步是在探索性曲线后选择的多种子复验对象，不是事先未看标签的模型。种子复验只检验训练稳定性。

## 结果边界

六个历史区间已经被前序研究使用；新代码的时间边界检查不能抹去这一事实。结果应同时报告五项指标、各折变化、未通过候选和官网已有成绩。1% 指五项逐折相对误差平均下降 1%，不是官方综合分提升。所有脚本均不自动提交比赛。

## 完整快照与最终候选

先阅读 `ROUND_RESULTS_20261101.md`。Release `generalization-complete-20261101` 的 `generalization_complete_20261101.tar.gz` 保存本轮全部训练权重、逐折预测、数据、代码和日志；不包含预训练模型原始权重。解压在独立目录可直接重算指标与导出CSV，无需再次训练。它包含两个同级项目，保留了Cell30旧缓存依赖。

```bash
for TRACK in cell30 grid273; do
  export TRACK
  .venv/bin/python cross_track_shrinkage.py
  .venv/bin/python load_gated_ablation.py
  .venv/bin/python complementary_fusion.py
  .venv/bin/python export_research_candidates.py
done
```

上述融合命令依赖快照中已经保存的Toto预测；若要从原始权重重跑Toto，先执行下一节。`submissions_20261101/*_candidate_summary.json` 对应各CSV来源与五指标变化。Grid研究版相对重建参考，不能沿用旧权重成绩。输出检查包括289行、正确时间戳/列序、非负有限值和CSV保存前后一致性。

## Toto固定专家复现

本轮实际运行的是 `toto-2==2.0.0`（导入名 `toto2`）；单独环境的增量依赖记录在 `toto_environment.lock.txt`，基础依赖由原环境提供。保持原基础环境不变：

```bash
uv venv --python 3.12 .venv_toto
uv pip install --python .venv_toto/bin/python --no-deps -r toto_environment.lock.txt
BASE_SITE=$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
TOTO_SITE=$(.venv_toto/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
printf '%s\n' "$BASE_SITE" > "$TOTO_SITE/base_environment.pth"
.venv_toto/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("Datadog/Toto-2.0-2.5B", revision="51a2812bbe449437c01b79c0e425ed578f335f5b", local_dir="models/toto25b", allow_patterns=["config.json","model.safetensors"])'
for TRACK in cell30 grid273; do
  export TRACK
  .venv_toto/bin/python large_expert_round.py
done
```

固定1152上下文、多变量联合、原始尺度，q40/q50平均作为点预测；不做微调。只测试固定10%有界修正，以及只使用过去已可见误差的权重选择。模型来源：[官方模型卡](https://huggingface.co/Datadog/Toto-2.0-2.5B)。

## 训练数值复现检查

```bash
TRACK=grid273 .venv/bin/python replay_probe.py
TRACK=grid273 .venv/bin/python strict_replay_probe.py
```

前者展示旧训练同种子不能完全重复的问题。后者开启严格确定性，使用等价矩阵插值替代CUDA线性插值反向，并检验前向/梯度一致性及两次完整500步训练预测一致性。旧失败日志保留在 `strict_replay_first_failure.log`，成功日志为 `strict_replay.log`。**这改变了运行算法，不能据此恢复已丢失的旧Grid权重。** 老训练入口没有静默切换；未来新训练若采用此机制，应登记为新的运行配置。
