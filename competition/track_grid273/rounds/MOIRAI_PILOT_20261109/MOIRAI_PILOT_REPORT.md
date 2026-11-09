# Moirai 2.0 Grid273 与 Cell30 历史试验（2026-11-09）

在 RTX 5090 上用 Salesforce 的 `moirai-2.0-R-small` 公开权重做零样本推理。每条赛道覆盖 861、1150、1439 三个起点，模型只接收起点前的历史，每次预测随后 289 个五分钟点。Grid273 使用全 273 网格，Cell30 使用全 30 小区。Grid273 同时保留起点 1439 的 TimeGPT 同款 24 网格评分。 [固定权重版本](https://huggingface.co/Salesforce/moirai-2.0-R-small/tree/30f43ff08c8494f4943ae1521e9d4e94a0fbb389)

每个起点分别跑原始流量和 `log1p` 输入，后者在推理后用 `expm1` 转回原单位。保存 0.1 至 0.9 的九个分位数，点预测取中位数，负值截到 0。权重取自基准预测，高流量融合的对数过渡区间在 Grid273 为 1 万至 10 万，在 Cell30 为 30 万至 100 万。低于区间不掺入 Moirai，高于区间其权重为 0.5。

## 三个历史窗口合并评分

Grid273 的基准是 V12。

| 方案 | MAE | RMSE | MAPE | Masked≥1万 | Masked≥10万 |
|---|---:|---:|---:|---:|---:|
| V12 | 120184.6315 | 536117.6982 | 283.6228 | 50.4059 | 39.9599 |
| Moirai 原始输入 | 149575.9824 | 646831.9572 | 1663.0897 | 51.9152 | 45.5644 |
| 基准＋原始输入高流量融合 | 130460.1273 | 574070.1580 | 323.8391 | 51.1174 | 41.9906 |
| Moirai 对数输入 | 146540.8155 | 621073.3863 | 815.5671 | 56.0785 | 44.3117 |
| 基准＋对数输入高流量融合 | 128922.0950 | 562421.5929 | 269.9857 | 50.9727 | 41.3627 |

Grid273 的对数输入融合使 MAPE 下降约 4.8%，RMSE 上升约 4.9%，其余三项也上升。

Cell30 的基准是 Frozen。

| 方案 | MAE | RMSE | MAPE | Masked≥30万 | Masked≥100万 |
|---|---:|---:|---:|---:|---:|
| Frozen | 418484.3083 | 852276.8989 | 31.8440 | 29.3759 | 25.9376 |
| Moirai 原始输入 | 519754.6424 | 984694.9971 | 38.5227 | 33.6661 | 33.2972 |
| 基准＋原始输入高流量融合 | 450642.6633 | 898859.3840 | 32.4972 | 30.0764 | 28.2025 |
| Moirai 对数输入 | 492740.2923 | 923167.1682 | 38.0264 | 35.1431 | 31.8248 |
| 基准＋对数输入高流量融合 | 440896.5849 | 872385.5181 | 33.1991 | 30.9639 | 27.7306 |

Cell30 的两种输入和两种融合在三个窗口合并后，五项误差均高于 Frozen。所有分数均为历史对照。

## 复算与重新推理

解压 ZIP，在归档根目录使用 Python 3.12 和 NumPy 运行 `python evaluate_moirai.py`。它校验输入与预测的 SHA256，重算窗口、合并窗口和 TimeGPT 匹配子集的指标。数据包含两个赛道的历史序列、历史验证真值、基准预测和 12 组分位数数组。模型配置、实际依赖和 GPU 审计分别在 `PLAN.json`、`ENVIRONMENT.json` 和 `GPU_AUDIT.json`。

重新推理时在归档副本中使用 `ENVIRONMENT.json` 记录的 CUDA Python 环境，从固定 revision 下载 `config.json` 与 `model.safetensors` 到 `weights/`，核对 `GPU_AUDIT.json` 的权重摘要。使用已验证的 Uni2TS 源码提交并运行下面的命令。

```bash
git clone --depth 1 --branch 2.0.0 https://github.com/SalesforceAIResearch/uni2ts.git
# 使用记录中支持 RTX 5090 的 CUDA Python 环境
PYTHONPATH="$PWD/uni2ts/src" python run_moirai_pilot.py
python evaluate_moirai.py
```

`prepare_panels.py` 记录如何从此前项目工作目录重建输入，ZIP 中已保存这一步产出的 `validation_inputs.npz`。

[完整归档和结果](https://github.com/Alert886/Aie1903-competition/releases/tag/moirai-grid273-cell30-pilot-20261109)
