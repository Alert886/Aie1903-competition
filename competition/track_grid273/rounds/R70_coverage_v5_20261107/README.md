# Grid 273 Coverage V5：综合优先研究候选

V5 在已反复使用的 1439 历史筛选窗口中，相对 V4 的 MAPE 下降 **15.8541%**，五项平均相对误差下降 **2.4637%**。代价是 MAE、RMSE、≥1万掩码误差分别上升 1.1504%、1.2179%、1.6599%；≥10万掩码误差下降 0.4926%。官网尚未评分，本版未实现五项同时下降。

## 统一参考下的完整变化

以下负数表示误差降低。V2/R70 均使用同一历史窗口的预测进行比较，表内变化不是官网涨幅。

| 指标 | V5 相对 V4 | V5 相对 V2 | V5 相对 R70 |
|---|---:|---:|---:|
| MAE | +1.1504% | +1.1199% | +0.4797% |
| RMSE | +1.2179% | +1.1848% | -0.1644% |
| MAPE | -15.8541% | -25.5064% | -33.2848% |
| MAPE_ge_10000 | +1.6599% | +1.7481% | +1.5747% |
| MAPE_ge_100000 | -0.4926% | -0.8633% | -1.0201% |

相对 V2 和 R70 的五项平均改善分别为 4.4634% 和 6.4830%，包含此前各轮贡献。本轮相对 V4 的独立文件增量为 2.4637%。综合值采用同一参考下的五项相对误差等权平均，不是官网另行公布的综合分。

## 修正的训练覆盖缺口

V4 新增专家从索引 336（2024-12-02 03:50，周一）开始取监督标签，因此没有周日标签进入这些专家的损失计算。R70/Chronos 等基础模型仍读过周日历史，这个缺口只针对相应新增专家的监督训练。

V5 从索引 48（2024-12-01 03:50）开始构造训练样本，补入 242 行周日标签，每行 273 个网格。短历史中尚不存在的日周期、父小区滞后值，使用已观察前缀统计并增加可用性标记。没有使用未来标签填充输入。比较条件均值与条件中位数作为预测起点，并沿用共享/网格嵌入模型、两个随机种子、6 个指标预测头与9类流量识别。

在用户 RTX 5090 上完成 **32 次新增训练、64 份检查点**：两个起点定义×两种参数共享设置×两个种子×861/1150/1439/1728 四个训练边界。每次为 600 步，保存第 200、600 步。CPU 负责特征和约束融合权重求解，GPU 负责专家训练及保存权重重放。本轮没有再次微调 Chronos 基础模型。

## 风险预算与对照

保留原保守标准：平均改善至少 0.5%，MAE/RMSE 上升不超过 0.2%，掩码误差上升不超过 0.4%。保守版相对 V4 平均改善 0.8859%，MAPE 下降 4.9269%。

主文件采用另外声明的综合优先标准：平均改善至少 1%，MAE/RMSE 和两项掩码误差的历史上升均不超过 2%。该门槛只用于已观察的历史筛选，无法保证官网未知测试上的退步也不超过 2%。

在相同综合优先风险预算下，旧 V4 专家重新融合平均改善 1.4753%，新专家为 2.4637%。这说明本轮结果不全来自放宽约束，但覆盖、输入标记与均值/中位数起点一起发生变化，不能将全部差额归因于周日标签。

开发阶段最激进的 overall_two 在历史筛选窗口上超过 2% 回退上限，已拒绝；最终采用已声明的 overall_one。所有候选、旧模型对照及拒绝结果均保留。

## 验证边界

861、1150 为开发窗口，1439 用于安全门槛筛选及版本选择，且这个窗口已在前期研究中被反复使用。因此本轮没有独立最终测试集，也没有可验证的周六隐藏真值。正式预测起点为 1728，全部专家训练标签都位于各自起点之前。

主文件已从 1439/1728 的 32 份专家检查点执行实际 GPU 重放，逐位复现预测、类别概率和融合输出；未来标签扰动不改变输入或预测。已核对 CSV 的 289 行、274 列、时间戳、列顺序和数值回读。保守版由同一组已核验专家按另一套融合权重生成。

主文件：`grid273_COVERAGE_V5.csv`，SHA256 `69e5e7b11171d3c59c991a4baf5e917552c3fe1a541908db1d8a4917698a824f`。保守候选：`grid273_COVERAGE_V5_BALANCED.csv`。

## 恢复与复现

[Release 下载主文件、保守版、完整训练归档及报告](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-coverage-v5-20261107)。归档包含本轮 64 份实际检查点、预测、完整源码与训练数据、短历史可用性配置、V4 固定参考预测和所有筛选结果；可重建的特征缓存未打包。

主文件恢复无需重新训练基础模型。旧专家对照的权重可从 [V4 归档](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-tiny-peak-v4-20261107)恢复；归档中也保留了 V2/V3/R70 历史比较预测。

实际训练环境为 Python 3.12、PyTorch 2.11.0+cu130、CUDA 13.0。在相应 CUDA 环境、归档根目录执行：

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python input/evaluate_grid_coverage.py --mode overall --data input/data --reference v4_reference_windows_20261107 --training grid_coverage_combined_20261107 --output grid_coverage_selected_20261107 --stage formal
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python input/verify_grid_hazard_peak.py --data input/data --reference v4_reference_windows_20261107 --training grid_coverage_combined_20261107 --output grid_coverage_selected_20261107 --origins 1439 1728
```

主 CSV 为生成的 `grid273_COVERAGE_V5_OVERALL.csv` 的同字节发布副本。单起点复训使用新的输出目录：

```bash
python input/grid273_sunday_coverage_gpu.py --anchor median --data input/data --origins 1728 --variants shared embedded --seeds 1903 2730 --steps 600 --checkpoints 200 600 --batch-size 16384 --output new_coverage_median
python input/grid273_sunday_coverage_gpu.py --anchor mean --data input/data --origins 1728 --variants shared embedded --seeds 1903 2730 --steps 600 --checkpoints 200 600 --batch-size 16384 --output new_coverage_mean
```
