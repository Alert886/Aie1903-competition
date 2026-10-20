"""Write final documentation and hash inventory; never changes frozen predictions."""
from pathlib import Path
import importlib.metadata
import platform,json
import bag_core as b

def record(path):return dict(path=Path(path).relative_to(b.P).as_posix(),sha256=b.sha(path))
def main():
    result=b.read(b.ROOT/'runs/confirmation.json')
    audit=b.read(b.ROOT/'runs/confirmation_independent_audit.json')
    assert audit['passed']
    row=result['candidates'][0];data=b.ev.Data()
    origins={}
    for o in b.ev.ALL+[1728]:
        point=b.ROOT/('runs/experts/point_bag' if o in b.DEV else 'runs/future_points/point_bag')/f'{o}.npy'
        prior=(b.PIT/'runs/experts/prior_mape' if o in b.DEV else b.ROOT/'runs/future_points/prior')/f'{o}.npy'
        origins[str(o)]=dict(inputs={name:record(path) for name,path in [('current',b.G/f'{o}.npy'),('point',point),('prior',prior)]},
                            expected=row['predictions'][str(o)])
    csv=b.P/row['official_csv']['path'];raw=csv.read_bytes()
    b.write(b.ROOT/'replay_manifest.json',dict(schema_version=1,name=row['name'],coefficients=row['recipe']['coefficients'],
        source_sha256=b.sha(b.ROOT/'predict_frozen.py'),frozen=record(b.ROOT/'runs/frozen.json'),origins=origins,
        columns=list(data.columns),timestamps=data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S').tolist(),
        official_csv_sha256=b.sha(csv),csv_lineterminator='\r\n' if b'\r\n' in raw else '\n',
        purpose='Cached CPU replay only. Raw inference requires checkpoint and frozen GPU runtime.',
        promoted=False))
    environment=dict(python=platform.python_version(),platform=platform.platform(),
        packages={n:importlib.metadata.version(n) for n in ['numpy','scipy','pandas']},
        native=b.read(b.ROOT/'runs/future_native_verification.json'))
    b.write(b.ROOT/'environment_delivery.json',environment)
    current=row['current']['all'];target=row['target']['all']
    summary=dict(name=row['name'],promoted=False,reason='Only three current-reference mean metrics improve; four required.',
        current=current,target=target,goal_met=False,official_csv=row['official_csv'],
        development=row['current']['development'],confirmation=row['current']['confirmation'],
        frozen=record(b.ROOT/'runs/frozen.json'),confirmation_record=record(b.ROOT/'runs/confirmation.json'),
        independent_audit=record(b.ROOT/'runs/confirmation_independent_audit.json'),
        native_audit=record(b.ROOT/'runs/future_native_verification.json'),
        seed_diagnostic=record(b.ROOT/'runs/confirmation_seed_sensitivity.json'),
        replay_entrypoint='fusion_pit_bagging_20261020/predict_frozen.py',
        final_selection='Parent global DEV order and dual-reference eligibility; no CONF reselection.',
        historical_exploration=True)
    b.write(b.ROOT/'delivery_summary.json',summary)
    table='\n'.join(f"| {metric} | {current['metric_gain_percent'][metric]:+.6f}% | {target['metric_gain_percent'][metric]:+.6f}% |"
                    for metric in b.ev.KEYS)
    text=f"""# 随机成熟历史 PIT 分布校准：固定五种子检验

本轮不升级：六区间相对运行时现行方案平均误差降低 **{current['mean_gain_percent']:.6f}%**，只有 **3/5** 项平均指标改善；旧固定目标累计降低 **{target['mean_gain_percent']:.6f}%**，未达到 1%。4/6 区间整体改善，最坏单项退步 {current['worst_single_deterioration_percent']:.6f}%。

| 指标 | 相对运行时现行方案改善 | 相对旧固定目标改善 |
|---|---:|---:|
{table}

正数表示误差降低。现行参考是 `calibration_loadshape_20261018/runs/final/load_shape_balanced_exclude_MAE`；旧固定目标是 `accuracy_seed_next/runs/objective_blend/equal_average`。不能用旧目标的五项改善掩盖对现行方案只有三项改善。

## 假设与边界

这是看到前一轮近邻 PIT 无效、随机库对照有微小收益后的**后续探索**。所有历史窗口反复曝光且相互重叠，既不称盲测，也不声称已经证明隐藏测试集泛化。

使用同一冻结 Toto 1B 的 context=256、9 个分位数。每个查询从已兑现历史均匀抽取 60 条记录，固定种子 42、1903、2026、7、17；不使用近邻编号、距离或未来真值路由。每个查询步按 `(历史绝对时间, 小区)` 的逆重复次数加权；只允许完整 289 点标签全部早于查询起点。残差概率按日内钟点对齐，289 步使用首步相位。

原生分位数排序并下限投影至 1；PIT 限制在 0.1–0.9，平坦分位数采用 midrank。99 个均匀先验概率与历史校准分布各占一半质量，使用相同的 MAPE 加权中位数决策。该中央分布无法恢复未建模的极端尾部。

两个主方向分别为“先逐种子求点预测，再平均五个点”和“先合并五个库，再求一点”；全库方向只作为匹配控制。共 **18 个结构/保护子集拟合 + 6 个校准控制 = 24 次**，仅在 DEV 720、864、1008 拟合和冻结一个候选。冻结后才运行 CONF 576、1152、1439 和最终 1728，无重新拟合或选择种子。

固定候选 `{row['name']}`：

```text
d = clip(g/(g+1e6) * (five_seed_point - identical_prior_point), -0.5*g, 0.5*g)
p = g + {row['recipe']['coefficients'][0]:.17g} * d + {row['recipe']['coefficients'][1]:.17g} * g
```

它仅加入校准增量，不直接把较弱的 c256 预测融合回来。DEV 平均改善 0.032701%，四项改善；CONF 平均改善 0.020137%，只有三项改善。最终 MAPE、M3 微幅退步，使它不满足四项改善门槛。五种子的单独替换也仅各三项六折均值改善，不能声称独立种子稳定通过。

## 先看哪些文件

- `delivery_summary.json`：机器可读结论和两参照结果。
- `protocol.json`、`source_registration.json`、`runs/frozen.json`：开发前边界与固定配方。
- `runs/development.json`：全部 24 个成功或失败拟合，含校准对照。
- `runs/confirmation.json`：固定配方的三个开发、三个确认及六区间结果。
- `runs/independent_audit.json`、`runs/confirmation_independent_audit.json`：独立指标、概率点决策、输入边界与 CSV 核验。
- `runs/confirmation_seed_sensitivity.json`：固定系数单种子诊断，不用于重新选型。
- `runs/final/{row['name']}/candidate_official.csv`：含 timestamp 首列的 289×218 研究候选，**未推荐提交**。

## 如何运行

在 `competition` 目录（本目录的上级；原研究环境名称为“数据竞赛”）运行：

```powershell
python fusion_pit_bagging_20261020/predict_frozen.py --origin 1728 --output pit_replay.csv
python fusion_pit_bagging_20261020/audit_confirmation.py
```

第一条只需 NumPy，按 `replay_manifest.json` 读取缓存重放；不会重新运行基础模型。输出必须尚不存在。记录的 NumPy 版本为 {environment['packages']['numpy']}，CSV 的逐字节一致性使用该版本检查。完整审计还需要 pandas、全部历史数据与源依赖。

完整原生推理入口为 `confirm_native.py`，需要固定 Toto checkpoint、官方 toto2 包、独立恢复的 Python 3.12.15 环境和 CUDA；只在全局 release 验证通过且输出目录为空时运行。`confirm.py confirm` 从原生分位数重建校准点及官方 CSV。它们拒绝覆盖结果，研究记录不可通过反复运行覆盖。

新生成 13 个原生起点；重复、未来替换、前缀截断及权重重载最大差为 0。首次原生预测约 0.712 秒，预热后约 0.209 秒，均是本轮新增 Toto c256 增量，**不是完整旧融合模型的端到端耗时**。首次远端启动只因缺少冻结 `pit_core.py` 导入依赖失败，补齐同 SHA 原文件后成功；原错误日志保留，模型配方未变。

本轮的 PIT 思想仅借鉴 [KReF](https://arxiv.org/abs/2608.06748)，损失决策参考 [MAPE 加权绝对损失研究](https://arxiv.org/abs/1605.02541)。这里是独立有限实验，不是论文完整复现或理论最优保证。
"""
    readme=b.ROOT/'README.md';assert not readme.exists();readme.write_text(text,encoding='utf-8')
    print('DELIVERY_TEXT_READY',flush=True)

if __name__=='__main__':main()
