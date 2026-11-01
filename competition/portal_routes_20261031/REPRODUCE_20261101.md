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
