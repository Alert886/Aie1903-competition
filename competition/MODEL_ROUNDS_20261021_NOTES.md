# model-rounds（实验归档备注）

## 目的
记录本机引入/评估的新模型轮次，**不替换**当前默认提交 CSV，也**不改动** `main` 上既有训练产物与推荐模型。

## 默认候选（不变）
`competition/temporal_round_20261018/runs/joint_final/distribution_balanced_exclude_none/candidate_official.csv`

## 归档内容（已并入 main，仅追加）
- `competition/model_round_20261020/`：CatBoost / FlowState / ModernTCN
- `competition/model_round_20261021/`：DLinear / N-HiTS / iTransformer / Kairos / TabPFN对照 / Timer-S1
- `competition/model_round_20261022/`：CUDA 门控/块均值/指标残差 / 小区分群 / Timer-S1(fp16修好) / TabPFN(无token)

## 进展（2026-10-21）
- 上述模型相对当前 G **均未过闸**，`default_csv_unchanged=true`
- 20261022 峰值：gated peak-seasonal α0.1 ≈ +0.08% mean_gain，未满闸门
- Timer-S1：CUDA fp16 全量 217×3 已跑通；相对 G 融合为负增益
- TabPFN-TS：仍缺 PriorLabs token，仅 matched LGB 对照
- **合并策略**：只新增 `model_round_*` 与本备注；未修改任何既有 `runs/final`、训练权重或推荐 CSV

## 相关 Release
https://github.com/Alert886/Aie1903-competition/releases/tag/competition-model-rounds-20261021

## 说明
本目录为实验归档与对照。除非另行过闸并明确升级流程，否则不得覆盖 `main` 的默认提交物。

## 20261023 对比 GitHub 推荐
- 推荐模型仍为 `matched_mean_exclude_M6`；新候选 ALL_SIX 相对其约 −0.046%，不升级。
