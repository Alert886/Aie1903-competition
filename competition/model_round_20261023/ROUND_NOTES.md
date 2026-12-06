# model_round_20261023 进展

## 相对实验基线 G（distribution_balanced_exclude_none）
- 方法：log1p + soft-peak × 高流量 + seasonal，α=0.08，×0.9993
- DEV/CONFIRM/ALL_SIX 可过 preferred_five；ALL_SIX mean_gain ≈ +0.045%
- 新候选仅写在 `runs/final/.../candidate_official.csv`，**未覆盖**默认 G

## 相对 GitHub 推荐模型 matched_mean_exclude_M6（已重跑）
- 推荐 CSV SHA：`43711dc459e0a6ce88a0d4bc5040ad003f4ea8565349f1822056c323538a8d6b`
- ALL_SIX：新候选 vs matched ≈ **−0.046%**（未超过推荐模型，未过闸）
- DEV ≈ −0.088%，CONFIRM ≈ −0.005%
- 明细：`runs/compare_vs_matched_mean.json`

## 结论
有相对 G 的小幅过闸提升，但**不能**替换 GitHub 当前推荐 `matched_mean_exclude_M6`。