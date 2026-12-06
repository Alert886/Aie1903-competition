"""Build the final comparison from saved predictions and measured execution records."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from audit_candidates import HERE,DEV,ORIGINS,METRICS,audit,sha,write_json,Data,metrics,current

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def main():
    diverse=HERE.parent/'fusion_balanced/followup_diverse'
    name='log_quantile40_l15_n150_joint5'
    predictions={o:np.load(diverse/f'runs/{"development" if o in DEV else "confirmation"}/{name}/{o}.npy') for o in ORIGINS}
    selected=audit(predictions,name,bootstrap=True)
    mainref=selected['references']['original'];previous=selected['references']['previous_tradeoff']
    folds=[r for r in selected['folds'] if r['reference']=='original']
    # The user relaxed the interval requirement after the strict freeze/confirmation.
    # This is an explicit retrospective shortlist review, not a new blind evaluation.
    candidates=[]
    for path in sorted((HERE/'runs').glob('*/audit.json')):
        value=read(path);ref=value['references']['original'];ff=[r for r in value['folds'] if r['reference']=='original']
        n=sum(r['mean_gain_percent']>0 for r in ff)
        candidates.append({'name':value['name'],'mean_gain_percent':ref['mean_gain_percent'],
            'five_average_metrics_improve':min(ref['metric_gain_percent'].values())>0,
            'mean_improved_intervals':n,'five_improved_intervals':sum(r['wins']==5 for r in ff),
            'worst_metric_deterioration_percent':max(0,-ref['minimum_gain_percent']),
            'relaxed_pass':n>=4 and ref['mean_gain_percent']>0 and min(ref['metric_gain_percent'].values())>0 and ref['minimum_gain_percent']>=-2,
            'five_average_metrics_improve_vs_previous':min(value['references']['previous_tradeoff']['metric_gain_percent'].values())>0})
    candidates.sort(key=lambda r:(not r['relaxed_pass'],-r['mean_gain_percent']))
    pd.DataFrame(candidates).to_csv(HERE/'runs/relaxed_ranking.csv',index=False)
    # Recompute seed summaries directly from the saved arrays, separately from agent reports.
    sensitivity=read(diverse/'runs/quantile15_seed_sensitivity.json')
    seed_summary=[]
    data=Data()
    for r in sensitivity['results']:
        directory=str(r['seed']) if isinstance(r['seed'],int) else 'equal_average'
        rr=[]
        for origin in ORIGINS:
            pred=np.load(diverse/f'runs/quantile15_sensitivity/{directory}/{origin}.npy')
            y=data.values[origin:origin+289];m=metrics(y,pred);ref=metrics(y,current(origin))
            rr.append([m[k]/ref[k] for k in METRICS])
        rr=np.asarray(rr)
        np.testing.assert_allclose(rr,np.array([f['baseline']['ratios'] for f in r['folds']]),rtol=0,atol=1e-12)
        seed_summary.append({'seed':r['seed'],'mean_gain_percent':100*(1-rr.mean()),
                             'all_five_average':bool((rr.mean(0)<1).all()),
                             'mean_improved_intervals':int((rr.mean(1)<1).sum()),
                             'worst_metric_deterioration_percent':max(0,float(100*(rr.max()-1)))})
    pure=read(HERE.parent/'lstm_pure_next/runs/summary.json')
    speed={kind:read(HERE/f'runs/shortlist_{kind}_benchmark_cuda.json')['records'][0] for kind in ['balanced','mean']}
    gpu_seconds=sum(read(HERE/f'runs/{n}.json')['gpu_stage_seconds'] for n in ['gpu_review_budget','gpu_dense_budget','gpu_shortlist_budget'])
    budget={'previous_recorded_gpu_stage_hours':2.536481540144887,
            'new_pure_gpu_stage_hours':pure['charged_gpu_stage_hours'],'new_review_gpu_stage_seconds':gpu_seconds,
            'recorded_cumulative_hours':2.536481540144887+pure['charged_gpu_stage_hours']+gpu_seconds/3600,
            'limit_hours':48,'note':'Stage wall time, not full-utilization GPU compute. Small profiling calls remain outside exact ledger; adding a conservative 60-second allowance still remains far below the limit.'}
    write_json(HERE/'runs/aggregate_budget.json',budget)
    final=HERE/'runs/final/balanced_relaxed_seed42.csv';df=pd.read_csv(final);data=Data()
    assert df.shape==(289,218) and df.columns.tolist()==['timestamp',*data.columns]
    assert np.isfinite(df[data.columns]).all().all() and (df[data.columns]>=0).all().all()
    assert pd.to_datetime(df.timestamp).tolist()==data.timestamps[1728:].tolist()
    np.testing.assert_allclose(df[data.columns],np.load(diverse/f'runs/final_predictions/{name}.npy'),rtol=2e-6,atol=.05)
    result={'selected':name,'user_relaxed_interval_requirement':True,'retroactive_shortlist_review':True,
            'selection_reason':'Five metrics improve on average against both strong original and previous retained candidate; every interval mean improves, and smaller worst single-metric retreat than the higher-average older candidate.',
            'main':mainref,'previous':previous,'seed_sensitivity':seed_summary,'shortlist':candidates,
            'pure_lstm':pure,'budget':budget,'csv_sha256':sha(final),'submitted':False,
            'blind_evaluation':False,'source_sha256':sha(__file__)}
    write_json(HERE/'runs/decision.json',result)
    (HERE/'figures').mkdir(exist_ok=True)
    matrix=np.array([[r[k] for k in METRICS] for r in folds])
    fig,ax=plt.subplots(figsize=(10.5,4.4),constrained_layout=True)
    im=ax.imshow(matrix,aspect='auto',cmap='RdYlGn',norm=TwoSlopeNorm(vmin=-.1,vcenter=0,vmax=max(1,matrix.max())))
    ax.set_xticks(range(5),METRICS);ax.set_yticks(range(6),[r['start'][5:16] for r in folds])
    for i in range(6):
        for j in range(5):ax.text(j,i,f'{matrix[i,j]:+.3f}%',ha='center',va='center',fontsize=9.5)
    ax.set_title('Frozen balanced candidate: error reduction vs strong original')
    fig.colorbar(im,ax=ax,label='Relative error reduction (%)');fig.savefig(HERE/'figures/fold_metric_gains.png',dpi=170);plt.close(fig)
    table='\n'.join('| '+r['start'][5:16]+' | '+' | '.join(f'{r[k]:+.4f}%' for k in METRICS)+f" | {r['mean_gain_percent']:+.4f}% | {r['wins']}/5 |" for r in folds)
    seedtable='\n'.join(f"| {r['seed']} | {r['mean_gain_percent']:.4f}% | {r['mean_improved_intervals']}/6 | {r['worst_metric_deterioration_percent']:.4f}% |" for r in seed_summary)
    speedtable='\n'.join(f"| {kind} | {r['original_implementation']['median_seconds']*1000:.2f} | {r['accelerated_original']['median_seconds']*1000:.2f} | {r['candidate']['median_seconds']*1000:.2f} | {r['candidate']['p95_seconds']*1000:.2f} |" for kind,r in speed.items())
    text=f'''# 两条路线优化后的取舍（2026-10-13）

按照用户最新要求，不再要求每个区间每个指标都改善。本次采用“至少 4/6 区间五项相对误差平均下降、总平均下降、五项指标六折均值优先全部改善、单项退步不超过原 2% 上限”的判断；另外完整报告逐区间指标，不隐藏代价。

推荐保留 **{name}（seed 42）** 作为均衡主候选：相对原强融合，五项相对误差平均下降 **{mainref['mean_gain_percent']:.4f}%**，**6/6 区间平均都下降**，五项六折均值全部改善；4/6 区间五项全胜，另两区间分别改善 3/5、4/5 项，最差单项退步仅 **{-mainref['minimum_gain_percent']:.4f}%**。相对上轮四项候选再下降 **{previous['mean_gain_percent']:.4f}%**，五项六折均值也均改善。

这个配方在放宽要求前已经冻结、训练并确认，之前因最早区间只有三项改善而淘汰；现在重新评价既有候选，**不是新训练取得一次额外提升**。没有重拟合权重，也没有根据确认结果挑随机种子。该结论是反复查看过且有重叠的历史回测，尚无官方隐藏测试集结果。

## 可选择的三个方案

| 方案 | 原强融合平均误差下降 | 最大单项退步 | 取舍 |
|---|---:|---:|---|
| 推荐：quantile15 + 周期 LSTM | 0.4840% | 0.0378% | 两个参考的五项均值都改善，退步较小 |
| 平均优先：已有 spareM6 树融合 | 0.5095% | 0.3563% | 相对原强融合五项均值都改善，但 MAE 仅改善 0.0091%；比上轮候选的 MAE/M3 均值退步 |
| 严格逐区间：linear L1 + 周期 LSTM | 0.3782% | 0 | 固定 seed42 六区间五项全部改善，但最小收益仅 0.002%，换种子不再逐项全胜 |

平均更高的 spareMAE（0.5956%）使 MAE 六折均值退步 0.1069%，因此按“五项均值优先”的偏好只作为取舍记录，不列为主方案。完整已冻结候选排名见 `runs/relaxed_ranking.csv`。这里的“平均”是六区间、五指标相对误差比值的等权平均，**不是官方综合分，也不是百分点**。

## 推荐方案的逐区间结果

正数表示误差下降，负数表示退步。

| 预测起点（2024年） | MAE | RMSE | MAPE | M3 | M6 | 平均 | 改善项数 |
|---|---:|---:|---:|---:|---:|---:|---:|
{table}

五项平均降幅：MAE {mainref['metric_gain_percent']['MAE']:.4f}%、RMSE {mainref['metric_gain_percent']['RMSE']:.4f}%、MAPE {mainref['metric_gain_percent']['MAPE']:.4f}%、M3 {mainref['metric_gain_percent']['M3']:.4f}%、M6 {mainref['metric_gain_percent']['M6']:.4f}%。

![各区间五指标相对误差变化](figures/fold_metric_gains.png)

## 两个智能体各自做了什么

纯 LSTM 智能体独立尝试 12 种结构/训练配置及早停检查，共 48 个开发检查点；只用比赛数据、随机初始化。主模型相对旧纯单模型平均改善 {pure['six_fold_gain_percent']:.3f}%，但 MAE/RMSE/M3 仍退步；相对强融合仍差 {pure['six_fold_fusion_gap_percent']:.3f}%。新旧都使用三种子平均时，新纯模型平均改善约 0.319%，仍存在指标取舍。模型容量增大、训练更多步没有稳定改善；300 至 1200 步的过拟合是实际观察，六天样本和约一天预测跨度是可能解释，不当作因果结论。纯路线保留研究，不替换主预测。

融合智能体完成 24 组负载/符号/波动门控，再按不同训练目标增加 12 组树融合。主线程另对冻结的新纯模型做 8 组组合，冻结两个后确认；平均虽改善 0.367%/0.391%，仍不如当前推荐。按实际预测误差互补选组合，比单看单模型好坏或 GPU 占用更有用。

新主候选在原强融合上加入 150 棵、15 叶的对数空间 0.4 分位数残差树，以及原有从零训练的周期 LSTM。5 个平滑负载权重由原模型预测值计算，分别组合两个有界修正，并作小幅校准；不读取未来真值来分档。所有混合系数仅在 DEV=[720,864,1008] 拟合并冻结，之后读取其余三个区间。它仍依赖 Chronos/TimesFM 等原融合组成，不能称为完全自主模型。

## 固定配方的随机种子敏感性

| 周期 LSTM 种子 | 原强融合平均误差下降 | 平均改善区间 | 最大单项退步 |
|---|---:|---:|---:|
{seedtable}

四种结果对原强融合的五项六折均值均改善。相对上轮候选的整体平均也全部下降，但其他种子/等权平均的 M3 均值略退；保留事先确定的 seed42，不事后换种子。时间块重采样仅作为描述性敏感性分析，见 `runs/{name}/audit.json`；它没有校正反复选模型的偏差，不能解读成盲测显著性证明。

## 时间、资源和验证

单台 RTX5090，同次测试串行，3 次预热、20 次 CUDA 同步重复；单位毫秒。

| 方案 | 原实现 | 加速版原方案 | 当前候选 | 当前 P95 |
|---|---:|---:|---:|---:|
{speedtable}

计时包括每次历史特征构造、树、LSTM 和融合，**基础大模型预测使用已校验缓存，其推理不在计时中**。当前精度候选比加速版原方案慢，不能宣称精度与速度同时胜过它。特征直接写入 float32 数组减少中间内存，已逐项确认与原特征相同。小树原生 CPU 推理实测约 46ms，GPU 约 12ms，故未采用 CPU 替换。

本轮纯 LSTM GPU 阶段 {pure['charged_gpu_stage_hours']:.4f} 小时；主线程重载/测速另 {gpu_seconds:.2f} 秒；累计记账 {budget['recorded_cumulative_hours']:.3f} 小时，仍低于 48 小时。短 profiling 不计入精确账本；即使额外预留一分钟仍远低于上限。不同 GPU 利用率不等于预测质量，不为占满显存额外扩大模型。

检查包括：树开发预测与独立重训完全一致、前缀/第289步检查、CPU/GPU 权重重载、原/优化特征逐项一致、六区间指标独立复算、CSV 289 行与 217 小区列顺序、有限非负无缺失。重载有小量浮点差，记录真实最大差而非宣称逐位相同。

## 队友先看和怎么运行

1. 本 README：最终取舍、限制与指标。
2. `runs/decision.json`、`runs/{name}/metrics.csv`：机器可读结果；同目录 `per_cell.csv`、`segments.csv` 解释小区和预测时段差异。
3. `../lstm_pure_next/output/jupyter-notebook/pure-lstm.ipynb`：已执行的纯模型教学 Notebook；`../lstm_pure_next/README.md`：训练入口。
4. `../fusion_balanced/followup_diverse/README.md`、`QUANTILE15_AUDIT.md`：融合结构、冻结系数、三种子与失败实验。

保留原工程的兄弟目录和缓存。服务器工程 `/ai/aiaiai/aie1903-next-20261013`，Python 为其中 `.venv/bin/python`；在本目录执行：

```bash
# 主候选，所有权重已训练；拒绝覆盖已有 CSV
python predict_shortlist.py predict --candidate balanced --device cuda --out my_balanced.csv
# 无 GPU 可运行主候选（速度较慢；CPU 重载已验证）
python predict_shortlist.py predict --candidate balanced --device cpu --out my_balanced_cpu.csv
# 平均优先的备选
python predict_shortlist.py predict --candidate mean --device cuda --out my_mean.csv
python predict_shortlist.py verify --candidate balanced --device cuda --origins 576 720 864 1008 1152 1439 1728
python predict_shortlist.py benchmark --candidate balanced --device cuda
```

正式预测文件：`runs/final/balanced_relaxed_seed42.csv`；平均优先备选：`runs/final/mean_relaxed_seed42.csv`；严格逐区间备选：`runs/final/balanced_five_seed42.csv`。主候选 SHA256 `{sha(final)}`。旧文件完整保留，**未提交比赛，未重新上传 GitHub**。

研究依据：[Gneiting 的评分函数与点预测论文](https://arxiv.org/abs/0912.0902)、[FFORMA 作者论文](https://robjhyndman.com/papers/fforma.pdf)与[官方代码](https://github.com/pmontman/fforma)、[SegRNN](https://arxiv.org/abs/2308.11200)、[LightGBM 官方参数](https://lightgbm.readthedocs.io/en/stable/Parameters.html)。仅借鉴动机和标准算法，不声称完整复现或发明算法。
'''
    (HERE/'README.md').write_text(text,encoding='utf-8')
    print('REVIEW_COMPLETE',result['selected'],result['main']['mean_gain_percent'],result['csv_sha256'])

if __name__=='__main__':main()
