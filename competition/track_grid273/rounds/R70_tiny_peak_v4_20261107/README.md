# Grid 273 Tiny/Peak V4：研究候选

V4 相对 V3，在已探索的 1439 历史窗口中五项等权平均相对误差下降 **0.9580%**。其中 MAPE 下降 5.0710%、≥10万掩码误差下降 0.1421%，MAE、RMSE、≥1万掩码误差分别上升 0.1320%、0.0886%、0.2025%。本轮未得到五项同时显著下降，官网尚未评分。

## 同一历史窗口的完整比较

以下数值为误差相对变化，负数表示误差降低。V2 是已有官网成绩的文件，但表内比较使用的是同一历史窗口的预测，不能把变化率当成官网涨幅。

| 指标 | V4 相对 V3 | V4 相对 V2 | V4 相对原 R70 |
|---|---:|---:|---:|
| MAE | +0.1320% | -0.0301% | -0.6630% |
| RMSE | +0.0886% | -0.0327% | -1.3657% |
| MAPE | -5.0710% | -11.4710% | -20.7149% |
| MAPE_ge_10000 | +0.2025% | +0.0868% | -0.0838% |
| MAPE_ge_100000 | -0.1421% | -0.3725% | -0.5300% |

五项平均相对误差相对 V2 降低 2.3639%，相对原 R70 降低 4.6715%。这两项包含此前 V2/V3 优化的贡献；本轮独立增量应看相对 V3 的 0.9580%。该综合值采用相同参考下的五项相对误差等权平均，并非官网另行公布的综合分。

## 本轮实际训练

使用用户的 RTX 5090，完成 **40 次训练、80 份检查点**：

- 16 次静态历史特征专家：9 个流量类别（单独识别 0、1、2～10 等极小流量）和 6 个面向 MAPE、MAE、RMSE、两项掩码与联合风险的预测头；比较共享模型与网格/父小区嵌入、两个随机种子。
- 16 次历史曲线专家：在上述模型中加入网格与父小区过去 24 小时曲线，经 20 分钟聚合后用卷积编码；同样比较两种参数共享设置和两个种子。
- 8 次峰值误差校准：用 R70 此前已观测的预测误差，训练网格、父小区、时段的层级效应；比较两种正则强度。

每次训练为 600 个优化步骤，保存第 200、600 步。原始特征专家批量 16384，历史曲线专家批量 8192。前两类训练使用从 336 起、间隔 48 的密集历史起点，重复覆盖的标签按覆盖次数降权；极小流量与高峰样本额外抽样后进行重要性校正。特征和标签均限制在各训练起点之前。

新增专家训练与保存权重的重放在 GPU 上完成，特征构造和 SLSQP 约束融合权重求解在 CPU 上完成。沿用 V3 的既有基础预测，本轮训练的是新增专家，并未再次微调 Chronos-2 基础模型。

## 选择、失败尝试与验证边界

861、1150 两个互不重叠窗口用于开发选择；冻结融合后在 1439 复验。全部历史窗口在此前研究中已被反复使用，因此这些结果都是回顾性研究结果，没有新增的独立留出集。正式预测起点为 1728，未使用任何官网隐藏真值。

静态特征方案的 MAPE 有改善，但 ≥1万掩码误差上升 0.4693%，超过预设 0.4% 上限，拒绝该方案。历史曲线模型单独通过门槛，但平均收益较小；两类专家融合后通过预设门槛。层级峰值校准在开发筛选中未入选；保留 V3 高峰预测的保护方案在后续窗口平均仅改善 0.2843%，低于预设 0.5% 下限，也拒绝。失败方案和全部训练权重均保留。

当前接受门槛：平均改善至少 0.5%，MAE/RMSE 的上升不超过 0.2%，任一掩码误差上升不超过 0.4%。通过门槛不等于五项同时下降。

已从 1439 和 1728 的 32 份专家检查点重新执行实际 GPU 推理，逐位复现预测、类别概率及最终融合输出；破坏未来标签不改变预测。CSV 检查覆盖 289 行、274 列、列顺序、时间戳、有限非负数值与回读一致性。

候选 SHA256：`792f3e3a587053a4458319591247e9e263507fcf5ad5bd076516cd8d98ed9c70`。

## 恢复

[Release 提供 CSV、40 次训练的权重与日志归档、完整对照结果和 SHA256 清单](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-tiny-peak-v4-20261107)。归档包含源码及数据、V3 固定参考预测、R70 各历史起点预测、训练计划、80 个实际检查点、预测及各轮冻结选择结果。可重新生成的特征缓存未打包。基础模型大权重及此前 V3 全链恢复见 [LoRA V3 归档](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-chronos-lora-v3-20261107)。

训练运行环境为 Python 3.12、PyTorch 2.11.0+cu130、CUDA 13.0；依赖记录见 `environment_tiny_peak.lock.txt`。在解压根目录及相应 CUDA 环境中执行：

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python input/evaluate_grid_hazard_peak.py --data input/data --reference v3_reference_windows_20261107 --training grid_combined_peak_20261107 --output grid_combined_peak_selection_20261107 --stage formal
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python input/verify_grid_hazard_peak.py --data input/data --reference v3_reference_windows_20261107 --training grid_combined_peak_20261107 --output grid_combined_peak_selection_20261107 --origins 1439 1728
```

复训需使用新的输出目录，示例：

```bash
python input/grid273_hazard_peak_gpu.py --data input/data --origins 1728 --variants shared embedded --seeds 1903 2730 --steps 600 --checkpoints 200 600 --batch-size 16384 --output new_tabular_run
python input/grid273_context_peak_gpu.py --data input/data --origins 1728 --variants shared embedded --seeds 1903 2730 --steps 600 --checkpoints 200 600 --batch-size 8192 --output new_context_run
python input/grid273_hierarchical_peak_gpu.py --data input/data --r70-predictions rebuilt/predictions --origins 1728 --output new_hierarchical_run
```
