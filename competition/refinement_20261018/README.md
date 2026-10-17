# 发布后继续优化：2026-10-18

本轮固定比较目标仍为 `accuracy_seed_next/runs/objective_blend/equal_average`，不因上轮发布而移动目标。上轮已发布的 `foundation_gate_20261018/load1000000_all_exclude_M6` 另作稳定参照。原定额外1%目标尚未完成，已发布结果为0.870623%。

所有历史区间已经看过且存在重叠；本轮只可能提供进一步的探索性回测证据。DEV为720、864、1008，后续固定检查为576、1152、1439，正式预测起点1728。每个子实验先登记有限设计、仅用DEV选定并冻结，再检查其余区间；本轮结果不能称为独立盲测。

## 已确认结果与阅读顺序

| 试验 | 六区间结果 | 处理 |
|---|---|---|
| 旧选择器数值边界审计 | 相对原目标下降0.923667%，相对已发布版只有两项改善 | 保留研究记录 |
| 匹配固定权重 / 区间宽度条件权重 | 最好相对原目标下降0.985365%；比发布版下降0.119293%，但只改善MAPE/M3 | 保留候选CSV，不替换默认，不把0.985%写成达到1% |
| 纯LSTM内部75/25组合 | 相对pure9下降0.275877%，四项均值改善，4/6区间改善 | 保留纯分支候选；仍比已发布融合差6.12637% |
| 新LSTM监督 / 遮挡重建预训练 | 冻结三种子均值分别比pure9差0.51806% / 2.48355% | 不替换旧纯模型 |
| 纯组合变化量迁移到融合 | 18个DEV拟合/对照，无合格候选 | 空冻结，未继续CONF |
| Toto分位数非负组合 | 18个DEV拟合/对照，无合格候选 | 空冻结，未继续CONF |
| Toto2.0 2.5B规模对照 | 18个DEV拟合/对照；直接替换1B时修正权重为0，独立加入的微弱收益只有三项改善 | 空冻结，未继续CONF，不替换默认 |

同一个百分比必须带上参照对象。纯分支的进步不是对混合模型的进步；对原目标底座的进步也不等于对最新发布版的进步。候选“保留”表示可审计的研究成果，不等于自动替换比赛推荐。

新LSTM的训练实验不是完全无效：600步重建后100步预测微调，比相同700总步数的监督控制平均好1.37835%，但只有3/6窗口更好，且个别指标波动很大；它仍落后现有pure9。增加训练复杂度有局部作用，但不足以抵消编码器/训练方案的总体差距。不能把对弱控制的改善说成对当前最佳模型的改善。完整GPU训练、验证、匹配控制及42次重载共记账994.332441秒（0.276203 GPU小时），固定权重重载全部逐点一致。

先看本README和已执行的 `output/jupyter-notebook/refinement-review.ipynb`；具体系数、逐折分数与失败原因分别在各实验目录的README、协议、冻结JSON及审计记录中。根级 `audit_fusion.py`、`audit_pure.py`、`audit_scale.py`独立重算指标及预测公式，不重新挑选确认区间上的赢家。

## 固定工作项

1. `selector_precision_20261018`：对旧选择器浮点边界做一次一致性审计。已完成，0.923667%但相对发布版仅两个均值改善，不升级默认版本。
2. `fusion_refine_20261018`：固定已有流量门控，增加Toto原生预测区间宽度作为条件权重特征；与参数及正则可比较的固定权重对照。最多18个拟合加6个校准对照，DEV最多冻结两个。
3. `lstm_refine_20261018`：纯自建路线。先检查已有多种子、不同训练目标的互补，再尝试折内遮挡重建预训练后进行LSTM预测微调；只用比赛训练前缀，不使用外部权重或教师预测。配套相同总更新数的监督控制，检查所有辅助特征是否泄漏被遮挡值。
4. 主流程独立复算候选，双报原目标与已发布方案的差异，检查原因与复现性，再更新GitHub。没有验证的新方向不替换默认下载候选。

本轮另完成 `branch_transfer_20261018` 和 `quantile_decision_20261018` 的有限试验；`foundation_toto_scale_20261018`只在相同输入配置下比较Toto2.0的1B与2.5B规模，不能算成又增加一个不同模型家族。尚未执行的后续方向见 `next_directions.md`，不计入成绩。

Toto2.5B的9,817,176,960字节权重已按官方SHA256核验；DEV实际未来数据突变、权重重新加载及根级独立复算均通过。较大模型约11.07GB峰值已分配显存，DEV后两次推理约0.684–0.688秒；这些是运行日志，不能当作20次预热测速。没有合格候选，因此没有生成该分支的正式CSV或继续增加其测速成本。

## 如何复现

仓库根目录安装 `competition/requirements-cpu.txt` 和 `competition/requirements-notebook.txt`，恢复公开数据与历史资源后运行：

```bash
python scripts/download_competition_data.py
python scripts/download_artifacts.py --profile history
python competition/refinement_20261018/build_report.py
python competition/refinement_20261018/audit_fusion.py
python competition/refinement_20261018/audit_pure.py
python competition/refinement_20261018/audit_scale.py
```

纯缓存候选只需NumPy和该实验打包的预测成员，不启动训练：

```bash
python competition/lstm_refine_20261018/predict_frozen.py --family cache --candidate head09_alpha0p25 --origin 1728 --output pure_cached_candidate.csv
```

权重重新推理与完整训练见纯分支README。外部9.8GB预训练权重不打包到Git或Release，下载脚本固定官方revision并检查SHA256。比赛提交仍由用户决定。

## 文献依据与实现界限

- [Forecast combinations: an over 50-year review](https://arxiv.org/abs/2205.04216)：归纳固定、时变与非线性组合，也讨论权重估计的局限。本项目不是该文的方法复现。
- [Bayesian forecast combination using time-varying features](https://arxiv.org/abs/2108.02082)：以特征影响组合权重。这里使用可解释的小参数条件线性组合，不声称实现贝叶斯组合。
- [PatchTST](https://arxiv.org/abs/2211.14730)：遮挡重建是可借鉴的自监督训练思路；本轮纯路线保持自建LSTM，不导入其Transformer架构或预训练权重。
- [Forecast evaluation for data scientists: common pitfalls and best practices](https://link.springer.com/article/10.1007/s10618-022-00894-5)：支持严格区分训练、选择与评估。本项目的反复历史探索必须单独说明，不能用原始预测的因果性证明整个选择流程是盲测。
