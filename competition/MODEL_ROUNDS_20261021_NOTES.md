# model-rounds-20261021（独立分支备注）

## 目的
记录本机引入/评估的新模型轮次，**不替换**当前默认提交 CSV。

## 默认候选（不变）
`competition/temporal_round_20261018/runs/joint_final/distribution_balanced_exclude_none/candidate_official.csv`

## 本分支内容
- `competition/model_round_20261020/`：CatBoost / FlowState / ModernTCN
- `competition/model_round_20261021/`：DLinear / N-HiTS / iTransformer / Kairos / TabPFN对照 / Timer-S1
- `competition/model_round_20261022/`：CUDA 门控/块均值/指标残差 / 小区分群 / Timer-S1(fp16修好) / TabPFN(无token)

## 结论摘要
- 上述模型相对当前 G **均未过闸**，`default_csv_unchanged=true`
- 20261022 峰值：gated peak-seasonal α0.1 ≈ +0.08% mean_gain，未满闸门
- Timer-S1：CUDA fp16 全量 217×3 已跑通；相对 G 融合为负增益
- TabPFN-TS：仍缺 PriorLabs token，仅 matched LGB 对照

## 相关 Release
https://github.com/Alert886/Aie1903-competition/releases/tag/competition-model-rounds-20261021

## 说明
本分支仅作实验归档与对照；请勿直接合并覆盖 `main` 的默认提交物，除非另行过闸并明确升级流程。
