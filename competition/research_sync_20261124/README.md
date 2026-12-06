# XMTech · 11 月竞赛研究汇总

本目录汇总截至 2026-11-24 的训练、回放、官方评分和生成候选。两赛道官网原分和优化演进见[完整成绩表](../../scores/SCORE_EVOLUTION.md)。封榜后的 117 份回执、十项定榜和技术路线见[2026-12-06 定榜记录](../../scores/final_20261206/README.md)。

## 更新时间线

| 时间（北京时间） | 工作内容 |
| --- | --- |
| 11 月 1–5 日 | 多轮模型家族融合，R65/R70、按流量区间的 Pareto 优化、八时段分解、周日分层留出。 |
| 11 月 6–9 日 | Cell 的峰值保护、风险库、官网反馈校准及 V2/Second Guarded；Grid 的 GPU 守护融合、LoRA、V5/V6/V12 与补训预算对照。 |
| 11 月 9–12 日 | 工作日封存验证、周末迁移、残差模型、同钟点校准、跨序列风险、正则化最小最大优化，另有 TimeGPT/Moirai 试跑和官网成绩历史对账。 |
| 11 月 14–17 日 | Cell 的 CLEAN7、多模型重加权、相对误差专项与峰值修复；Grid 的多家族六起点、原生因果修正、跨赛道权重转移和 GPU 低流量试验。 |
| 11 月 19–24 日 | Cell 的已评分组合、跨赛道协变量和低流量的加权中位数收缩；Grid 的尾部 MoE、分时段周末形状、掩码阈值和波动率分档，以及按昼夜拆分的官网探针。 |

## 归入 `main` 的 50 个实验目录

| 赛道 | 实验目录 | 原研究分支 |
| --- | --- | --- |
| Cell 30 | [aggregate_gls_residual_20261111](../track_cell30/rounds/aggregate_gls_residual_20261111) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [aggressive_four_feedback_20261117](../track_cell30/rounds/aggressive_four_feedback_20261117) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [aligned_crossseries_combo_20261112](../track_cell30/rounds/aligned_crossseries_combo_20261112) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [base_model_official_probe_20261117](../track_cell30/rounds/base_model_official_probe_20261117) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [boosted_residual_20261111](../track_cell30/rounds/boosted_residual_20261111) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [calendar_residual_weekday_20261109](../track_cell30/rounds/calendar_residual_weekday_20261109) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [cell_stable_weekday_20261109](../track_cell30/rounds/cell_stable_weekday_20261109) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [cisco_aligned_rollout_20261111](../track_cell30/rounds/cisco_aligned_rollout_20261111) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [cisco_forecast_residual_20261111](../track_cell30/rounds/cisco_forecast_residual_20261111) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [conditioned_conic_20261112](../track_cell30/rounds/conditioned_conic_20261112) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [conic_pointwise_20261112](../track_cell30/rounds/conic_pointwise_20261112) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [crossseries_forecast_risk_20261111](../track_cell30/rounds/crossseries_forecast_risk_20261111) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [eight_phase_sealed_20261109](../track_cell30/rounds/eight_phase_sealed_20261109) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [flow_band_training_weekday_20261109](../track_cell30/rounds/flow_band_training_weekday_20261109) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [foundation_exact_risk_residual_20261111](../track_cell30/rounds/foundation_exact_risk_residual_20261111) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [foundation_pooled_residual_20261111](../track_cell30/rounds/foundation_pooled_residual_20261111) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [guarded_affine_weekday_20261109](../track_cell30/rounds/guarded_affine_weekday_20261109) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [lexicographic_capacity_20261112](../track_cell30/rounds/lexicographic_capacity_20261112) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [official_four_model_reweight_20261117](../track_cell30/rounds/official_four_model_reweight_20261117) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [peak_repair_20261115](../track_cell30/rounds/peak_repair_20261115) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [peak_stability_20261115](../track_cell30/rounds/peak_stability_20261115) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [peer_forecast_transfer_20261112](../track_cell30/rounds/peer_forecast_transfer_20261112) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [periodic_gp_residual_20261111](../track_cell30/rounds/periodic_gp_residual_20261111) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [pointwise_output_bound_20261112](../track_cell30/rounds/pointwise_output_bound_20261112) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [probability_night_peak_weekday_20261109](../track_cell30/rounds/probability_night_peak_weekday_20261109) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [probability_soft_midband_weekday_20261109](../track_cell30/rounds/probability_soft_midband_weekday_20261109) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [rank1_rel3_guarded_20261114](../track_cell30/rounds/rank1_rel3_guarded_20261114) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [regularized_maximin_20261112](../track_cell30/rounds/regularized_maximin_20261112) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [roadmap_allfive_1pct_20261112](../track_cell30/rounds/roadmap_allfive_1pct_20261112) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [second_guarded_diagnosis_20261112](../track_cell30/rounds/second_guarded_diagnosis_20261112) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [second_guarded_residual_20261111](../track_cell30/rounds/second_guarded_residual_20261111) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [signed_cached_residual_20261111](../track_cell30/rounds/signed_cached_residual_20261111) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [tabpfn_local_residual_20261111](../track_cell30/rounds/tabpfn_local_residual_20261111) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [tabpfn_native_ts_20261111](../track_cell30/rounds/tabpfn_native_ts_20261111) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [ten_agent_review_20261112](../track_cell30/rounds/ten_agent_review_20261112) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [trial23_research_export_20261112](../track_cell30/rounds/trial23_research_export_20261112) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [uniform_official_20261115](../track_cell30/rounds/uniform_official_20261115) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Cell 30 | [weekend_transfer_20261111](../track_cell30/rounds/weekend_transfer_20261111) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Grid 273 | [absolute_targets_r70_20261109](../track_grid273/rounds/absolute_targets_r70_20261109) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Grid 273 | [all5_1pct_and_rank1_20261114](../track_grid273/rounds/all5_1pct_and_rank1_20261114) | [grid273-cellstyle-joint-repair-20261117](https://github.com/Alert886/Aie1903-competition/tree/grid273-cellstyle-joint-repair-20261117) |
| Grid 273 | [balanced_transfer_20261115](../track_grid273/rounds/balanced_transfer_20261115) | [grid273-cellstyle-joint-repair-20261117](https://github.com/Alert886/Aie1903-competition/tree/grid273-cellstyle-joint-repair-20261117) |
| Grid 273 | [bounded_transfer_20261112](../track_grid273/rounds/bounded_transfer_20261112) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Grid 273 | [cell30_weight_transfer_20261117](../track_grid273/rounds/cell30_weight_transfer_20261117) | [grid273-cellstyle-joint-repair-20261117](https://github.com/Alert886/Aie1903-competition/tree/grid273-cellstyle-joint-repair-20261117) |
| Grid 273 | [cellstyle_joint_repair_20261117](../track_grid273/rounds/cellstyle_joint_repair_20261117) | [grid273-cellstyle-joint-repair-20261117](https://github.com/Alert886/Aie1903-competition/tree/grid273-cellstyle-joint-repair-20261117) |
| Grid 273 | [eight_phase_sealed_20261109](../track_grid273/rounds/eight_phase_sealed_20261109) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Grid 273 | [multifamily_6origin_20261115](../track_grid273/rounds/multifamily_6origin_20261115) | [grid273-cellstyle-joint-repair-20261117](https://github.com/Alert886/Aie1903-competition/tree/grid273-cellstyle-joint-repair-20261117) |
| Grid 273 | [native_causal_refine_20261117](../track_grid273/rounds/native_causal_refine_20261117) | [grid273-cellstyle-joint-repair-20261117](https://github.com/Alert886/Aie1903-competition/tree/grid273-cellstyle-joint-repair-20261117) |
| Grid 273 | [night_peak_r70_20261109](../track_grid273/rounds/night_peak_r70_20261109) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |
| Grid 273 | [timegpt_weekday_guard_20261109](../track_grid273/rounds/timegpt_weekday_guard_20261109) | [grid273-timegpt-weekday-guard-20261109](https://github.com/Alert886/Aie1903-competition/tree/grid273-timegpt-weekday-guard-20261109) |
| Grid 273 | [weighted_r70_20261109](../track_grid273/rounds/weighted_r70_20261109) | [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) |

## 研究分支与现有发布归档

| 分支 | 提交 |
| --- | --- |
| [cell30-aggressive-four-feedback-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-aggressive-four-feedback-20261117) | [1b40be9f576f](https://github.com/Alert886/Aie1903-competition/commit/1b40be9f576f50a6b5626965a6dce1b9284dfa71) |
| [cell30-base-model-probe-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-base-model-probe-20261117) | [ca94981b03b9](https://github.com/Alert886/Aie1903-competition/commit/ca94981b03b999e9c585eb5ca0fd7d4b54d4d89d) |
| [cell30-calendar-residual-weekday-20261109](https://github.com/Alert886/Aie1903-competition/tree/cell30-calendar-residual-weekday-20261109) | [5e3f47cdd3ef](https://github.com/Alert886/Aie1903-competition/commit/5e3f47cdd3effe2deb7012550f2a4ab85592817e) |
| [cell30-clean7-multifamily-guarded-20261114](https://github.com/Alert886/Aie1903-competition/tree/cell30-clean7-multifamily-guarded-20261114) | [605db928e03b](https://github.com/Alert886/Aie1903-competition/commit/605db928e03b439dbff7fcacd9c683540084dc22) |
| [cell30-eight-phase-sealed-20261109](https://github.com/Alert886/Aie1903-competition/tree/cell30-eight-phase-sealed-20261109) | [32338c8049c4](https://github.com/Alert886/Aie1903-competition/commit/32338c8049c4bad18c5e9ef7eeb4c6e5d33ddc35) |
| [cell30-flow-band-training-weekday-20261109](https://github.com/Alert886/Aie1903-competition/tree/cell30-flow-band-training-weekday-20261109) | [3278661db155](https://github.com/Alert886/Aie1903-competition/commit/3278661db155661d12dc919d063ab49f7fab47d0) |
| [cell30-guarded-affine-weekday-20261109](https://github.com/Alert886/Aie1903-competition/tree/cell30-guarded-affine-weekday-20261109) | [62e19b5b4951](https://github.com/Alert886/Aie1903-competition/commit/62e19b5b4951a69aecc2803d3a1d8128ba5faad1) |
| [cell30-official-four-model-reweight-20261117](https://github.com/Alert886/Aie1903-competition/tree/cell30-official-four-model-reweight-20261117) | [a590af528e0e](https://github.com/Alert886/Aie1903-competition/commit/a590af528e0e8077de5a0f8ec6001c78c302f42b) |
| [cell30-peak-event-balanced-20261115](https://github.com/Alert886/Aie1903-competition/tree/cell30-peak-event-balanced-20261115) | [d724557d424c](https://github.com/Alert886/Aie1903-competition/commit/d724557d424cf26c7aa406af33bec33b7a1f2bbb) |
| [cell30-peak-stability-20261115](https://github.com/Alert886/Aie1903-competition/tree/cell30-peak-stability-20261115) | [71f14512a4b6](https://github.com/Alert886/Aie1903-competition/commit/71f14512a4b6b44ea3e2bf231e33331515c0380f) |
| [cell30-probability-night-peak-weekday-20261109](https://github.com/Alert886/Aie1903-competition/tree/cell30-probability-night-peak-weekday-20261109) | [b5e3b66094d0](https://github.com/Alert886/Aie1903-competition/commit/b5e3b66094d0ca1fc2de4b48eaaafdc7d11122b2) |
| [cell30-second-guarded-residual-research-20261111](https://github.com/Alert886/Aie1903-competition/tree/cell30-second-guarded-residual-research-20261111) | [d71aeb476f8e](https://github.com/Alert886/Aie1903-competition/commit/d71aeb476f8ef85dd71e22877704270105f52c1d) |
| [cell30-stable-cell-weekday-20261109](https://github.com/Alert886/Aie1903-competition/tree/cell30-stable-cell-weekday-20261109) | [b14e0d8a9943](https://github.com/Alert886/Aie1903-competition/commit/b14e0d8a9943ae982462b0e66e64e43aa931bfec) |
| [cell30-uniform-risk-diagnosis-20261115](https://github.com/Alert886/Aie1903-competition/tree/cell30-uniform-risk-diagnosis-20261115) | [26308c77b3b1](https://github.com/Alert886/Aie1903-competition/commit/26308c77b3b1a2d225ec8660d1018a918e58a83b) |
| [grid273-absolute-targets-20261109](https://github.com/Alert886/Aie1903-competition/tree/grid273-absolute-targets-20261109) | [7540fc915417](https://github.com/Alert886/Aie1903-competition/commit/7540fc915417d1055a95595b0574c1fe749bcb76) |
| [grid273-balanced-relative-20261115](https://github.com/Alert886/Aie1903-competition/tree/grid273-balanced-relative-20261115) | [bac31c0373b2](https://github.com/Alert886/Aie1903-competition/commit/bac31c0373b21ff8de48eead8596e9ea1db7aec8) |
| [grid273-cell30-weight-transfer-20261117](https://github.com/Alert886/Aie1903-competition/tree/grid273-cell30-weight-transfer-20261117) | [da2060e3d02f](https://github.com/Alert886/Aie1903-competition/commit/da2060e3d02f4612e4bb3b2b56a1b5fc8fb6b727) |
| [grid273-cellstyle-joint-repair-20261117](https://github.com/Alert886/Aie1903-competition/tree/grid273-cellstyle-joint-repair-20261117) | [264f2587d6f2](https://github.com/Alert886/Aie1903-competition/commit/264f2587d6f2a7b8038705e179bfa185cc56c727) |
| [grid273-eight-phase-sealed-20261109](https://github.com/Alert886/Aie1903-competition/tree/grid273-eight-phase-sealed-20261109) | [e28f81383cd9](https://github.com/Alert886/Aie1903-competition/commit/e28f81383cd9e4476cab7a7eeef9c5c9e7359e49) |
| [grid273-multifamily-6origin-20261115](https://github.com/Alert886/Aie1903-competition/tree/grid273-multifamily-6origin-20261115) | [56bdd3373d59](https://github.com/Alert886/Aie1903-competition/commit/56bdd3373d5988394b376ba88bd0b2bd7e0114e2) |
| [grid273-native-causal-refine-20261117](https://github.com/Alert886/Aie1903-competition/tree/grid273-native-causal-refine-20261117) | [1eb461aa0793](https://github.com/Alert886/Aie1903-competition/commit/1eb461aa07936cbb241ebf4685ba91358c00d4c3) |
| [grid273-native-joint-continuation-20261114](https://github.com/Alert886/Aie1903-competition/tree/grid273-native-joint-continuation-20261114) | [112bae89d963](https://github.com/Alert886/Aie1903-competition/commit/112bae89d963305711d50eb821d8b3a0044401d3) |
| [grid273-timegpt-weekday-guard-20261109](https://github.com/Alert886/Aie1903-competition/tree/grid273-timegpt-weekday-guard-20261109) | [5a34a2222066](https://github.com/Alert886/Aie1903-competition/commit/5a34a22220665c4a6244c87012dfbd6ad3db53e3) |
| [official-score-history-20261111](https://github.com/Alert886/Aie1903-competition/tree/official-score-history-20261111) | [e7b4e7521d73](https://github.com/Alert886/Aie1903-competition/commit/e7b4e7521d73b42b0eac193f03d244e36e50dbb5) |
| [weekend-transfer-research-20261111](https://github.com/Alert886/Aie1903-competition/tree/weekend-transfer-research-20261111) | [a8847c102c99](https://github.com/Alert886/Aie1903-competition/commit/a8847c102c9912af73a6d0eb5b89c5989bd273da) |

| Release | 附件数量 | 归档大小（MiB） |
| --- | ---: | ---: |
| [grid273-cellstyle-joint-repair-20261117](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-cellstyle-joint-repair-20261117) | 3 | 153.8 |
| [cell30-second-guarded-residual-research-20261111](https://github.com/Alert886/Aie1903-competition/releases/tag/cell30-second-guarded-residual-research-20261111) | 1 | 99.5 |
| [moirai-grid273-cell30-pilot-20261109](https://github.com/Alert886/Aie1903-competition/releases/tag/moirai-grid273-cell30-pilot-20261109) | 5 | 28.2 |
| [cell30-timegpt-pilot-20261109](https://github.com/Alert886/Aie1903-competition/releases/tag/cell30-timegpt-pilot-20261109) | 6 | 0.9 |
| [grid273-timegpt-pilot-20261109](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-timegpt-pilot-20261109) | 6 | 3.9 |
| [grid273-v12-official-20261109](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-v12-official-20261109) | 5 | 1.2 |
| [grid273-r8-budget-control-20261109](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-r8-budget-control-20261109) | 5 | 665.5 |
| [cell30-second-guarded-official-20261108](https://github.com/Alert886/Aie1903-competition/releases/tag/cell30-second-guarded-official-20261108) | 5 | 1.0 |
| [cell30-relative-v2-official-20261108](https://github.com/Alert886/Aie1903-competition/releases/tag/cell30-relative-v2-official-20261108) | 6 | 46.7 |
| [cell30-score-calibrated-20261107](https://github.com/Alert886/Aie1903-competition/releases/tag/cell30-score-calibrated-20261107) | 6 | 10.6 |
| [grid273-r8-v5-fusion-v6-20261107](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-r8-v5-fusion-v6-20261107) | 5 | 113.8 |
| [grid273-coverage-v5-20261107](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-coverage-v5-20261107) | 8 | 295.9 |
| [grid273-tiny-peak-v4-20261107](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-tiny-peak-v4-20261107) | 4 | 293.0 |
| [grid273-chronos-lora-v3-20261107](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-chronos-lora-v3-20261107) | 4 | 585.8 |
| [grid273-balanced-v2-20261107](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-balanced-v2-20261107) | 4 | 5.6 |
| [grid273-r70-gpu-guarded-20261106](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-r70-gpu-guarded-20261106) | 2 | 29.9 |
| [cell30-frozen-overall-20261106](https://github.com/Alert886/Aie1903-competition/releases/tag/cell30-frozen-overall-20261106) | 2 | 6.0 |
| [cell30-xmtech-percentage-specialists-20261106](https://github.com/Alert886/Aie1903-competition/releases/tag/cell30-xmtech-percentage-specialists-20261106) | 5 | 9.5 |
| [cell30-risk-bank-upgrade-20261106](https://github.com/Alert886/Aie1903-competition/releases/tag/cell30-risk-bank-upgrade-20261106) | 5 | 513.4 |
| [cell30-joint-peak-upgrade-20261106](https://github.com/Alert886/Aie1903-competition/releases/tag/cell30-joint-peak-upgrade-20261106) | 5 | 291.4 |
| [cell30-guarded-joint-ridge-20261106](https://github.com/Alert886/Aie1903-competition/releases/tag/cell30-guarded-joint-ridge-20261106) | 5 | 230.5 |
| [round28-cell30-residual-20261103](https://github.com/Alert886/Aie1903-competition/releases/tag/round28-cell30-residual-20261103) | 1 | 28.0 |
| [round27-cell30-specialists-20261103](https://github.com/Alert886/Aie1903-competition/releases/tag/round27-cell30-specialists-20261103) | 1 | 228.6 |
| [round26-cell30-protected-20261103](https://github.com/Alert886/Aie1903-competition/releases/tag/round26-cell30-protected-20261103) | 1 | 10.4 |
| [round25-cell30-events-20261103](https://github.com/Alert886/Aie1903-competition/releases/tag/round25-cell30-events-20261103) | 2 | 15.4 |
| [round24-grid273-dual-20261103](https://github.com/Alert886/Aie1903-competition/releases/tag/round24-grid273-dual-20261103) | 3 | 85.5 |
| [round23-grid273-middle-20261103](https://github.com/Alert886/Aie1903-competition/releases/tag/round23-grid273-middle-20261103) | 2 | 83.8 |
| [round22-grid273-protected-20261103](https://github.com/Alert886/Aie1903-competition/releases/tag/round22-grid273-protected-20261103) | 2 | 90.7 |
| [round21-grid273-shared-20261103](https://github.com/Alert886/Aie1903-competition/releases/tag/round21-grid273-shared-20261103) | 2 | 52.9 |
| [round20-grid273-generalization-20261103](https://github.com/Alert886/Aie1903-competition/releases/tag/round20-grid273-generalization-20261103) | 2 | 81.5 |
| [round19-grid273-active-20261103](https://github.com/Alert886/Aie1903-competition/releases/tag/round19-grid273-active-20261103) | 3 | 64.7 |
| [round18-grid273-balanced-20261103](https://github.com/Alert886/Aie1903-competition/releases/tag/round18-grid273-balanced-20261103) | 3 | 17.1 |
| [round17-grid273-specialists-20261103](https://github.com/Alert886/Aie1903-competition/releases/tag/round17-grid273-specialists-20261103) | 7 | 481.1 |
| [round16-grid273-balanced-20261102](https://github.com/Alert886/Aie1903-competition/releases/tag/round16-grid273-balanced-20261102) | 3 | 82.5 |
| [round15-grid273-structure-20261102](https://github.com/Alert886/Aie1903-competition/releases/tag/round15-grid273-structure-20261102) | 2 | 100.8 |
| [round14-dense-cell30-20261102](https://github.com/Alert886/Aie1903-competition/releases/tag/round14-dense-cell30-20261102) | 2 | 22.7 |
| [round13-cell30-feedback-20261102](https://github.com/Alert886/Aie1903-competition/releases/tag/round13-cell30-feedback-20261102) | 2 | 33.5 |
| [round12-dynamic-gate-20261102](https://github.com/Alert886/Aie1903-competition/releases/tag/round12-dynamic-gate-20261102) | 2 | 410.6 |
| [round11-cell30-balanced-20261102](https://github.com/Alert886/Aie1903-competition/releases/tag/round11-cell30-balanced-20261102) | 3 | 101.8 |
| [round10-toto-tail-20261102](https://github.com/Alert886/Aie1903-competition/releases/tag/round10-toto-tail-20261102) | 4 | 506.7 |
| [round09-toto-gate-20261102](https://github.com/Alert886/Aie1903-competition/releases/tag/round09-toto-gate-20261102) | 3 | 365.9 |
| [round08-mape-20261102](https://github.com/Alert886/Aie1903-competition/releases/tag/round08-mape-20261102) | 3 | 88.3 |
| [round07-20261102](https://github.com/Alert886/Aie1903-competition/releases/tag/round07-20261102) | 4 | 372.1 |
| [environment-handoff-20261101](https://github.com/Alert886/Aie1903-competition/releases/tag/environment-handoff-20261101) | 1 | 0.1 |
| [round06-20261101](https://github.com/Alert886/Aie1903-competition/releases/tag/round06-20261101) | 1 | 835.7 |
| [score-feedback-20261101](https://github.com/Alert886/Aie1903-competition/releases/tag/score-feedback-20261101) | 1 | 278.4 |
| [generalization-complete-20261101](https://github.com/Alert886/Aie1903-competition/releases/tag/generalization-complete-20261101) | 1 | 801.5 |
| [round05-20261101](https://github.com/Alert886/Aie1903-competition/releases/tag/round05-20261101) | 1 | 907.9 |
| [generalization-phase1-20261101](https://github.com/Alert886/Aie1903-competition/releases/tag/generalization-phase1-20261101) | 1 | 234.9 |
| [portal-history-20261101](https://github.com/Alert886/Aie1903-competition/releases/tag/portal-history-20261101) | 1 | 7.9 |
