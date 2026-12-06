# model_round_20261022

目标：在**不升级默认 CSV**的前提下，完成四件事：

1. CUDA / RTX 5060 Ti 可用（本机 `torch 2.11+cu128`）
2. 融合改道：时段/流量门控、半小时块均值残差、指标专用残差
3. 收尾 Timer-S1（修配置 + fp16/cuda）与 TabPFN-TS（有 token 则跑）
4. 小区分群专家有限对照

门槛沿用既有 DEV 闸门；主参照仍是 `distribution_balanced_exclude_none`。
