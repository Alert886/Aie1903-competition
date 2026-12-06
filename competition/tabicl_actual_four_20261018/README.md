# 已有固定树模型配方：按用户实际四项要求复核

这是一项**看过开发结果后的独立探索**，不是原实验的盲测，也不是重新收敛出的最优解。原 `foundation_tabicl_20261018` 的源码、54 组拟合与两个冻结候选保持不变。

原严格实验额外要求受保护指标至少改善 0.01%，并要求优化器报告收敛。五个既有有限有界配方虽不满足这些额外条件，但实际满足用户的两参考四项改善、总体下降、多数窗口改善和逐折单项退步不超过 2%。本目录只从这五个配方中，按“开发五项优先、旧目标开发收益取七位小数降序、系数平方范数、名称”选择唯一固定配方，**不重新拟合任何系数**。原优化器状态及最小约束余量完整保存在协议中，不宣称求解最优性。

所选专家来自同特征的 LightGBM-L1 对照，不是 TabICL 预训练模型的贡献。继续使用原始流量、576 点前缀、官方时间与历史周期特征；未来目标为空，预测后 289 点。确认四个起点只生成一套 CPU 树模型预测，与原两个候选复用，不增加基础模型推理。

树模型的重复一致性检查会重新拟合同一历史样本；不是读取序列化树权重。通用 metadata 沿用 `reload_first_cell_max_error` 字段名，实际含义以此说明为准。

先看 `protocol.json`、`runs/frozen.json` 和 `runs/development_audit.json`。父级统一 `global_frozen` 登记后，才允许 `infer_cpu.py` 生成确认及正式起点专家；结果统一保存在原分支的 `runs/forecasts/lightgbm_raw_c576`，新脚本来源和本协议 SHA 另行绑定。`actual_four.py confirm` 输出同一标准的双参考六折报告及带时间戳 289×218 CSV，`audit.py` 独立重算指标、冻结排序、保存数组和 CSV。

在 `competition` 目录（本目录上级）运行；若从 GitHub 仓库根目录运行，路径加 `competition/`：

```bash
python tabicl_actual_four_20261018/actual_four.py register
python tabicl_actual_four_20261018/audit.py
# 只有父级global_frozen已写入后：
python tabicl_actual_four_20261018/infer_cpu.py
python foundation_tabicl_20261018/fit_tabicl.py confirm
python tabicl_actual_four_20261018/actual_four.py confirm
python tabicl_actual_four_20261018/audit.py
```

归档中已存在的登记或确认结果不允许覆盖。先复制到独立工作目录重现。默认发布取舍遵循父级统一开发排序，不依据确认成绩重排或调参；历史窗口此前已多次曝光。

<!-- COMPLETED_RESULT -->
## 已完成：未通过保留要求

固定配方 `lightgbm_raw_c576_exclude_MAE`，系数 `[0.015103019062137199, -0.0009260736259879399]`。六折相对已发布方案平均误差降低 **0.002352684%**，仅 2/5 项平均指标改善、3/6 个窗口平均改善。

| 指标 | 相对已发布方案误差下降 |
|---|---:|
| MAE | -0.001973388% |
| RMSE | 0.049612061% |
| MAPE | -0.029177777% |
| M3 | 0.003900539% |
| M6 | -0.010598013% |

正数为改善，负数为退步。相对旧目标平均降低 0.873056438%；未达到至少四项、过半窗口的要求，也未达到本次 1% 目标。保存的正式格式 CSV 仅为失败实验记录，不能当作推荐提交文件。

四个新起点只运行 CPU 树模型；前缀替换与重复拟合检查通过，未初始化 CUDA。没有对未入选的 TabICL 做后续多种子推理，也不声称三种子稳定。
