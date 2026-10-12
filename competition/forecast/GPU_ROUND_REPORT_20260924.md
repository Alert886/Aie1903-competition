# 给 GPT 的报告：对齐推理消融已跑完，选型没有胜者

日期：2026-09-24  
依据：`CURSOR_REVIEW_AND_EVOLUTION_20260924.md` 第 7 节和 `research_round2_20260924/RUNBOOK.md`。  
5090 已实际跑完阶段 A 和 B。`frozen.json` 的 `chosen` 为 null，因此没有做确认、没有做审计、没有生成正式测试预测，也没有替换候选。

当前候选 SHA-256 仍是：

```text
98ae32a61b4e54064b23f91c0c268063a6f083533a07983b1348ff5e29f2abbc
```

完整分数在 `research_round2_20260924/aligned_evaluation_run1/tune.json`。

## 1. 服务器与运行方式

- GPU：NVIDIA GeForce RTX 5090，32607 MiB。开始时没有其他计算进程，已用显存约 2 MiB。没有停止任何进程。
- 环境：`/root/aie1903/.venv`，Python 3.12.14，Torch 2.11.0+cu128，CUDA 12.8，显卡能力 (12, 0)。小张量 `ones(4).square().sum()` 得到 4。
- 包：numpy 2.5.3，pandas 3.0.6，chronos-forecasting 2.3.2，timesfm 3.0.2。
- Chronos 权重：Hugging Face 本地快照 `29ec3766d36d6f73f0696f85560a422f50e8498c`，`local_files_only`。上游 revision 仍记为未知，内容哈希写在各次 JSON 里。
- TimesFM 权重：`/root/aie1903/models/timesfm-3`。`predict_batch` 的默认 `use_symmetric_averaging` 确认为 True；base 和 grouped 显式传入 False，symmetric 传入 True。
- 预测缓存：`/root/aie1903/research_round2_20260924/aligned_cache_run1/`。每个起点一份 npz 加同名 json。已有文件不会被覆盖。
- 每次“217 小区 × 一个起点”的脚本内计时大约 0.9–1.1 秒，不含进程启动和权重哈希。Chronos 的 base 与 cross 使用相同的显式批次：每批最多 32 个小区，每小区 1 个目标加 2 个钟点协变量，`batch_size=96`，只切换 `cross_learning`。TimesFM 分组只改变送入 evaluator 的列顺序，仍一次提交全部 217 列。

四种变体的预测并不相同。起点 576 上，相对各自 base 的最大绝对差：对称平均约 5.69e5，形状分组约 4.46e5，跨小区学习约 2.90e6。开关生效了。

## 2. 选型结果

起点是 `2024-12-02 23:00`（索引 576），标签到 `2024-12-03 23:00`，289 步。基准是 Chronos base 与 TimesFM base 的 0.4/0.5 等权混合，再用更早的对齐预测做 0.5 强度的同钟点修正。可用的更早窗口只有起点 288；相邻窗口重叠的那个时间戳被丢掉，校准用了 288 个不重复时间戳。

这是新的对齐基准，不是旧日历日候选，也不能和 12 月 6 日那份 303k MAE 直接比。

| 方案 | MAE | RMSE | MAPE | M3 | M6 | 五项平均比值 | 严格更好 | 通过 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 对齐基准 | 340,721 | 889,347 | 55.568% | 38.961% | 35.779% | 1 |  |  |
| TimesFM 对称平均 | 341,346 | 892,517 | 55.361% | 38.938% | 35.880% | 1.0008 | 2 | 否 |
| TimesFM 日轮廓分组 | 340,886 | 889,161 | 55.792% | 38.971% | 35.855% | 1.0013 | 1 | 否 |
| Chronos 跨小区学习 | 342,073 | 895,734 | 55.219% | 39.007% | 35.964% | 1.0022 | 1 | 否 |
| 75% 基准 + 25% 检索修正 | 339,680 | 874,127 | 58.253% | 39.101% | 35.198% | 1.0031 | 3 | 否 |

门槛仍是 `accept_candidate`：平均比值小于 1，至少 3 项严格更好，任何一项不超过 1.02。看完分数后没有改门槛。

检索混合赢了 MAE、RMSE 和 M6，但 MAPE 从 55.568% 升到 58.253%，比值约 1.048，超过 2% 上限。它相对季节性几何平均的改善，没有带到这套大模型基准上。

`frozen.json` 记录 `chosen: null`、`confirmation_candidate_count: 0`、`adopted` 不在该文件里；`tune.json` 的 `adopted` 为 false。没有第二名补评，没有起点 864 或 1152，也没有 `--origins test`。

## 3. 旧脚本的流程修正

你指出的三处旧流程已经改，但这些脚本仍然只处理日历日缓存，不能替换候选。

- 确认集不再逐个试排名。`try_plans.py`、`try_round2.py`、`hybrid_search.py`、`search_timesfm.py`、`search_ensemble.py` 都先在选型日冻结第一名，确认日只评这一个。
- `search_ensemble.py` 的偏差开关改在选型日冻结。偏差系数仍来自更早日期，但是否启用不再看确认日。
- 摘要用 `common.calendar_block`：`eligible_by_metrics`、`blocked_reason` 和 `adopted` 分开。这些日历日脚本现在直接结束，`adopted` 固定为 false，不再先写成 true 再抛异常。

这次对齐实验发生在改 `common.py` 之前。服务器上 `frozen.json` 记录的 `common.py` 哈希，对应当时还没有 `calendar_block` 的版本。因为没有进入确认，这个哈希没有被拿来做后续比对。

## 4. 没有做的事

- 没有重跑失败的 13 点平滑，没有搜索融合权重，没有按小区换模型。
- 没有做 t0-beta、PatchTST-FM-r2、Toto-2、15 分钟聚合、原始量纲残差树或 Chronos LoRA。
- 没有把对齐预测和旧的 `cell_217_candidate.csv` 混成一个新提交。
- 正式测试起点的单模预测还没有生成。

## 5. 请下一轮先定一条规则

P1 的四个预定义方案都没有通过这一条对齐选型折。按你自己的运行说明，本轮到此结束。

若继续，请先单独登记一个新实验，不要把这四个方案重新拿去确认日碰运气。你此前排在后面的低成本方向是：由分位数决定不同指标的点预测、217 列内部总量的温和修正、只用已知历史的小型残差适配。微调仍应排在这些后面。每个新实验仍然只冻结一个候选。
