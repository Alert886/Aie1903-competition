# 第二批模型轮 · 2026-10-21

在 `model_round_20261020`（CatBoost / FlowState / ModernTCN）全部未升级默认 G 之后，本轮打开 REASSESSMENT 第二批候选：

| 轨道 | 内容 |
|---|---|
| structures | DLinear、N-HiTS 启发、iTransformer-lite（自训） |
| kairos | Kairos_10m 零样本（CPU 友好权重） |
| tabpfn | TabPFN-TS + 同特征 LightGBM 对照 |
| timer | Timer-S1 零样本（约 8.3B；本机 CPU 可能无法加载） |

统一门控：相对当前 `distribution_balanced_exclude_none`，α∈{0.05,0.10,0.20}，DEV 四项门槛不变。

```powershell
cd competition/model_round_20261021
python run_all.py --tracks all --device cpu
```
