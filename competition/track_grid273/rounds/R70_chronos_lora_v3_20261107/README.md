# Grid 273：Chronos-2 LoRA V3 研究候选

相对 `grid273_R70_GPU_BALANCED_V2.csv`，在已探索的 1439 历史窗口中五项误差均下降，五项等权平均相对误差下降 1.4742%。官网尚未评分，不能据此声称超过 R84 或获得新的榜首。

| 指标 | 同窗口 V2 | LoRA V3 | 相对下降 |
|---|---:|---:|---:|
| MAE | 123811.606464 | 123611.145848 | 0.1619% |
| RMSE | 563092.138779 | 562409.958213 | 0.1211% |
| MAPE | 799.412949 | 745.517455 | 6.7419% |
| MAPE_ge_10000 | 49.701210 | 49.643817 | 0.1155% |
| MAPE_ge_100000 | 39.410116 | 39.319213 | 0.2307% |

## 训练与融合

在用户 RTX 5090 上实际训练 Chronos-2 的 LoRA 适配器。每次训练仅更新 1,206,912 个 LoRA 参数；基础模型权重冻结。比较父小区排序后的 13 组×21 网格联合任务与 273 个逐网格任务，每类均比较原始流量和 log1p 目标。

联合版为 240 步、批量 32、学习率 1e-5，保存 80/240 步；逐网格版为 480 步、批量 128、学习率 3e-5，保存 160/480 步。861、1150、1439、1728 各自独立训练，共 16 次有效训练、32 份适配器检查点。每个起点的最后可用标签均为起点减一。

比较微调后 21 个分位数构造的均值、中位数、MAPE 和两项掩码损失对应的分布动作，以及微调前后差值修正。用开发窗口选择四个流量区间内的非负有界融合，并将修正幅度缩至 80%。高于 100 万的预测修正上限为 2%，其他点按流量设置上限。正式 CSV 的每个点都来自同一套冻结规则。

收益来源需要区分：后续复验中，去掉 LoRA 后融合仍改善 1.3662%；使用 LoRA 后改善 1.4742%。两者相差约 0.1081 个百分点。微调主要补回 MAE、RMSE 和掩码指标；该消融中单项 MAPE 略弱于冻结权重对照。

## 验证边界

861、1150 两段互不重叠的历史标签用于方案选择；规则冻结后在 1439 复验。上述窗口已在前期多轮研究中使用，因此均为回顾性结果，没有新的独立留出集。1728 为正式预测起点，没有官网测试真值。自定义综合值是相对同一个参考文件的五项相对误差的等权平均，并非官网另行公布的综合分。

第一轮仅用联合 LoRA 的方案在 1439 的 ≥1万掩码误差上升 0.6366%，超出预设 0.5% 限制，已拒绝。增加逐网格训练及直接分布预测后，当前方案通过预设门槛，开发汇总平均改善 4.1967%，1439 五项全部改善。所有对照及失败结果均保留。

已从保存的适配器重新执行 1439、1728 的实际 GPU 推理，核对分位数、融合输出逐位一致；破坏未来标签不改变预测。适配器可在临时目录重新指定基础模型路径后加载。CSV 已验证 289 行、274 列、列顺序、时间戳和数值回读。

CSV SHA256：`eb9f81b2be0f607d738cdc7c42163441358b3b71745b9cb5e44287d64fb5b170`。

## 恢复与复现

[Release 下载 CSV、训练适配器、预测与日志完整归档](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-chronos-lora-v3-20261107)。归档保留 `input/` 源码和训练数据、六个物理训练目录及相对链接、两轮选择结果、V2 历史预测、环境锁定文件。基础模型大权重不重复打包；需准备 `amazon/chronos-2`，`model.safetensors` SHA256 为 `ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42`。V2 基础预测的完整生成链可使用此前 V2 与 R70 的发布归档恢复。

在归档根目录创建环境、安装 `environment_lora.lock.txt` 对应依赖、准备基础模型后，可运行以下命令复现候选。辅助模块集中在归档 `input/`，本目录源文件用于代码审阅。

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python input/evaluate_grid_lora_v2.py --stage formal --data input/data --reference v2_reference_windows_20261107 --grouped grid_lora_dev_20261107 --univariate grid_lora_uni_dev_20261107 --output grid_lora_joint_selection_20261107
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python input/verify_grid_lora_v3.py --data input/data --reference v2_reference_windows_20261107 --grouped grid_lora_dev_20261107 --univariate grid_lora_uni_dev_20261107 --output grid_lora_joint_selection_20261107 --weights models/chronos2 --origins 1439 1728 --replay
```

单个起点复训示例（使用新的输出目录）：

```bash
python input/grid273_chronos_lora.py --data input/data --weights models/chronos2 --origins 1728 --steps 240 --checkpoints 80 240 --output new_grouped_run
python input/grid273_chronos_lora_v2.py --data input/data --weights models/chronos2 --origins 1728 --steps 480 --checkpoints 160 480 --group-size 1 --batch-size 128 --learning-rate 3e-5 --output new_univariate_run
```

GitHub 检查覆盖当前 5 个分支、49 个标签和 49 个 Release，未找到 R84 原始 CSV 或其专属归档；找到的是官网成绩记录。不能用猜测的融合替代原始 R84。
