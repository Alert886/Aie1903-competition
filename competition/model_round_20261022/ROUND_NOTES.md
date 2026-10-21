# model_round_20261022

## 目的
在不升级默认 CSV 的前提下，完成优先项 1–4：CUDA PyTorch、门控/块均值/指标残差融合、Timer-S1+TabPFN、小区分群。

## 默认候选（不变）
`temporal_round_20261018/runs/joint_final/distribution_balanced_exclude_none/candidate_official.csv`

## 环境
- GPU: NVIDIA GeForce RTX 5060 Ti 16GB
- torch: 2.11.0+cu128（`cuda_available=true`）
- HF/Torch 缓存：`D:\caches\...`

## 轨道结果（相对当前 G，DEV 720/864/1008）
| 轨道 | 峰值 mean_gain% | 过闸 | 备注 |
|------|----------------:|:----:|------|
| gated (tod/traffic × seasonal/…) | ≈ +0.079（peak seasonal α=0.1） | 否 | 未满 ≥4 指标 / preferred_four |
| block_mean | ≤ calibrate 0.995（+0.014） | 否 | 专家残差未优于校准对照 |
| metric_residual | 同上 | 否 | |
| clusters k=4 seasonal | 负增益为主 | 否 | |
| timer raw c576 fp16 | α 融合负增益 | 否 | 全 217×3 已推理 |
| tabpfn | matched LGB 对照 only | 否 | 无 PriorLabs token |

## Timer 修复
1. 本地 `modeling_TimerS1.py` / `ts_generation_mixin.py`：fp16 下 `torch.tensor(1.0)` / `torch.zeros` / `quantile.float()` 导致 Float×Half。
2. `zeroshot_timer.py`：流量原值溢出 fp16 → 外置 float64 RevIN，`generate(..., revin=False)` 后再反变换。

## 结论
`any_upgrade=false`，`default_csv_unchanged=true`。本轮产物仅作实验归档。
