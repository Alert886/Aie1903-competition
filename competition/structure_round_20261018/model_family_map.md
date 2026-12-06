# 已经测过什么

公开榜单用于提出候选，是否加入本项目由同起点历史预测决定。下表是实验索引，**不是统一模型排行榜**：不同旧实验的直接参考可能不同，不能把目录里的增益相加，或把原生模型分数与融合分数混排。

| 家族或方法 | 本项目中的角色或已知结论 | 对应记录 |
|---|---|---|
| Chronos-2、TimesFM、原有时刻修正 | 早期底座，后续融合继续复用其固定预测 | 原 `forecast` 工程与各版本冻结配方 |
| 纯 LSTM | 仅用比赛前缀、从随机权重训练；另有多个种子及头的组合 | `lstm_accuracy_next`、`lstm_refine_20261018` |
| LightGBM 历史残差与预测流量分档 | 已有融合的一部分；门控使用预测流量，不能使用未来真值分档 | `fusion_frontier/README.md` |
| IBM TTM | 已做过独立预训练分支实验，不能当作本轮新模型重复计算 | `fusion_frontier/README.md` |
| Moirai-2.0-R-small | 18 个专家的该次单家族融合无有效权重，单家族冻结为空 | `foundation_moirai_20261018/README.md` |
| IBM Granite PatchTST-FM-r2 | 18 个专家；该次跨家族联合权重仅为浮点量级 | `foundation_granite_20261018/README.md` |
| Toto-2.0-1B | 目前稳定版新增的有效专家；六折相对固定目标下降0.870623% | `foundation_gate_20261018/README.md` |
| 更大 Toto 2.5B | 固定规模对照没有通过开发筛选；大参数量不自动带来收益 | `foundation_toto_scale_20261018/README.md` |
| t0-gamma | 24个拟合、6个校准对照未找到四项实际改善方案 | `foundation_t0_20261018/README.md` |
| Sundial | 原生专家和后续风险解码均有记录；部分有界修正未通过六折保留条件 | `foundation_sundial_20261018`、`signed_sundial_20261018` |
| Time-MoE | 已完成8专家及固定组合对照，冻结为空 | `foundation_timemoe_20261018/README.md` |
| TabICLv2 与同特征树模型 | 本轮独立考察时间特征表格回归；结果与保留结论以审计汇总为准 | `foundation_tabicl_20261018/README.md` |
| Toto 季节差分 | 本轮改变预测目标，另有固定四项微升提案的单独检验 | `foundation_difference_20261018`、`difference_actual_four_20261018` |
| LSTM 的 SAM、EMA、轨迹权重平均 | 本轮考察训练稳定性；单种子试验与三种子方差检验分开登记 | `lstm_flatness_20261018`、`lstm_flatness_seeds_20261018` |

单家族权重为零只说明该次输入、配方与约束下没有保留证据，不能推断这个模型家族普遍无效。某个原生模型很差，也可能在很小的权重下补偿底座偏差；这种作用必须单独验证，不能按模型数量推断准确率。

本轮复核 [Moirai 官方仓库](https://github.com/SalesforceAIResearch/uni2ts) 后确认本项目已经测试过该公开家族，因此没有重复下载或把它宣传成新候选。`research_dedup.json` 保存本地旧结论的哈希。
