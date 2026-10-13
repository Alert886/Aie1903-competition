# 五项均衡融合：本轮未找到合格升级

独立智能体在已有预测缓存上测试了 24 个有界融合配置，包含残差树、从零训练的周期 LSTM，以及平滑负载校准。开发折中有配方同时胜过原强基准和上轮折中候选的全部五项指标；冻结后复验，最早区间仍出现 MAE、M3 退步，**三个冻结候选均不满足“每个区间至少四项改善”**，因此不替换旧默认方案。

这里的原强基准是 `fusion_frontier/runs/final_models/{origin}/candidate.npy`。另一个比较对象是上轮四指标折中候选 `fusion_next/runs/tradeoff/seed42/{origin}.npy`。没有改用更弱的旧基准。

## 结果

| 冻结候选 | 六折平均改善：原基准 | 六折平均改善：上轮候选 | 原基准单项最大退步 | 每折五项 | 每折至少四项 |
|---|---:|---:|---:|---|---|
| sign3_dual_minimum_p0.001 | 0.48047% | 0.40477% | 0.22091% | 不满足 | 不满足 |
| sign3_baseline_p0.001 | 0.48996% | 0.41405% | 0.29061% | 不满足 | 不满足 |
| volatility3_baseline_p0.001 | 0.47401% | 0.39800% | 0.15711% | 不满足 | 不满足 |

平均改善为 `100 × (1 − 五项相对误差比值平均数)`，不是比赛官方综合分。以第一行为例，六折平均 MAE、RMSE、MAPE、M3、M6 分别改善约 0.2083%、0.3070%、0.9102%、0.2202%、0.7567%，但最早区间只有三项胜过原基准、两项胜过上轮候选。不能把五项的六折平均改善说成每一折都改善。

这是有限探索的失败结论，不是证明所有融合方法都不可能满足五项要求。所有六个区间此前已多次曝光并重叠，本轮冻结复验也不是全新的独立盲测。

## 方法与约束

固定开发起点 `720、864、1008`；冻结后仅复验 `576、1152、1439`。首先登记全部 24 个配置：四种结构 × 三个正则强度 × 两种指标约束。

- 结构：3 个预测负载档；5 个平滑负载档；3 档加辅助分支升降方向；3 档加历史波动软门控。
- 分支：已冻结的 300 棵浅层误差树，以及 144 点输入、600 步更新、seed 42 的周期 LSTM。
- 双基准约束取每折每指标两基准中较小的误差，优先最大化最弱指标改善幅度；另一组只约束原强基准，同时报告相对上轮候选的真实差距。
- 每个辅助分支权重限制在 0～0.3，两个分支合计至多 0.6；辅助预测的对数偏离截断为 ±log(1.5)；校准系数限制在 ±0.08。
- 预测特征只使用冻结模型预测、预测负载、分支升降方向和起点之前的历史波动。没有使用未来真实负载分档或未来残差。
- 只从开发折按登记规则冻结 3 个配方，复验后没有再拟合、缩放或更换权重。

开发拟合是对完整五项指标的解析梯度约束优化，并非随机尝试几个融合权重。`balanced.py` 记录约束和选择顺序；`protocol.json` 记录数据/预测文件 SHA256。所有旧工程、权重和冻结记录均未修改。本轮使用 CPU 与已验证缓存，新增 GPU 用量为 0。

## 复现与交付

保持同级 `fusion_frontier/`、`fusion_next/`、`lstm_scratch/`、`lstm_robust/` 等原目录布局。依赖为 Python、NumPy、SciPy、pandas；精确版本见 `environment.json`。不需要重新训练外部模型或下载权重。

```bash
# 冻结之后仍可重复的验证和交付重算
python balanced.py verify
python handoff.py

# 研究过程的命令顺序；登记、冻结和复验禁止覆盖已有记录
# python balanced.py register
# python balanced.py search
# python balanced.py freeze
# python balanced.py confirm
```

`runs/metric_gains.csv` 为逐区间、双基准、五项相对改善表；`runs/screen.json` 保留 24 个成功或失败开发实验；`runs/frozen.json` 保存固定系数；`runs/confirmation.json` 保存唯一一次复验；`runs/handoff.json` 汇总重载与指标复算。

`runs/development/<名称>/<起点>.npy` 和 `runs/confirmation/<名称>/<起点>.npy` 保存完整预测。`runs/experimental_final/<名称>.npy` 是正式起点的实验输出，仅供后续方法比较，**不属于通过要求的候选**，没有导出比赛提交 CSV。

程序接口：`balanced.predict(recipe, origin)`；`recipe` 是 `runs/frozen.json` 中 `selected` 的一项。接口会核验输入缓存哈希，并生成非负、有限的 `289 × 217` 预测。

验证包括所有结构的前缀扰动不变性、五项指标与原函数精确一致、解析梯度的有限差分检查、六折预测重载一致、1728 起点输出形状/非负/有限。初始化遇到两项工程问题：环境没有可选的 threadpoolctl，改用导入 NumPy 前设置线程环境变量；不同内存布局导致历史波动计算约 1e-9 的舍入差异，改用连续数组后逐位一致。两项均在搜索前修复；保留的 `protocol_before_prefix_roundoff_fix.json` 没有产生任何拟合或确认结果。

## 研究依据

[Elliott 与 Timmermann 的一般损失融合研究](https://www.sciencedirect.com/science/article/pii/S0304407603002690)说明，平方误差下合适的融合权重未必适合其他损失。本轮因此同时约束 MAE、RMSE、MAPE 与阈值 MAPE。

[Accuracy and diversity 的多任务融合研究](https://arxiv.org/abs/2310.20545)为互补分支和条件化权重提供方法动机；这里仅实现低维有界融合，不声称复现论文神经架构。[Corrected Forecast Combinations](https://arxiv.org/abs/2601.09999)讨论在预测起点已知的误差结构，可支持保守、可观测的校正思路；本轮没有借用其宏观经济实验结果来保证本数据收益。
