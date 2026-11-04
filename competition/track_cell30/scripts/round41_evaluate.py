"""Score frozen Sunday transfer predictions once. No training or selection here."""
from pathlib import Path
import json
import platform
import numpy as np
import pandas as pd
from round33_protocol import METRICS,metrics,read,write,sha
from round41_fit import OUT,PRIMARY,ORIGINS

LABELS={
    'weekday_clock_mean':'工作日同钟点均值', 'weekday_last_day':'最近工作日曲线', 'weekday_fourier':'工作日 Fourier',
    'lstm_simple':'工作日重训小型 LSTM', 'lstm_legacy_multiscale':'工作日重训多尺度 LSTM',
    'early_dual_foundation':'早期 Chronos＋TimesFM 双专家核心',
    'R30_style_weekday_refit':'R30 方法结构对照', 'R36_style_weekday_refit':'R36 方法结构对照',
    'R38_style_rmse_mape_high':'R38 三指标校准 A 结构对照','R38_style_relative_three':'R38 三指标校准 B 结构对照'}


def render_table(rows):
    head='| 方案 | MAE | RMSE | MAPE | Masked ≥30万 | Masked ≥100万 |\n|---|---:|---:|---:|---:|---:|'
    return head+'\n'+'\n'.join('| '+LABELS.get(r['model'],r['model'])+' | '+' | '.join(f'{r[k]:,.4f}' for k in METRICS)+' |' for r in rows)


def diagnostics(y,p):
    return dict(zip(METRICS,metrics(y,p))) | dict(mean_truth=float(y.mean()),mean_prediction=float(p.mean()),bias=float((p-y).mean()))


def main():
    folder=OUT/'evaluation';result_file=folder/'results.json'
    assert not result_file.exists(),'Already scored. Read saved results; do not re-open this holdout for tuning.'
    manifest=read(OUT/'frozen/manifest.json');plan=read(OUT/'plan.json')
    assert not manifest['sunday_labels_used'] and not manifest['official_scores_used']
    assert sha(OUT/'weekday_train.csv')==manifest['training_source_sha256']
    for name,digest in manifest['prediction_hashes'].items():assert sha(OUT/name)==digest
    truth_path=OUT/'sunday_validation_ONLY.csv';assert sha(truth_path)==plan['validation_source_sha256']
    frame=pd.read_csv(truth_path);y=frame.iloc[:,1:].to_numpy(float);dates=pd.to_datetime(frame.iloc[:,0])
    assert y.shape==(288,30) and (dates.dt.dayofweek==6).all()
    assert dates.iloc[0].hour==dates.iloc[0].minute==0 and str(dates.iloc[-1])=='2024-12-01 23:55:00'
    folder.mkdir(exist_ok=True);rows=[];segments=[];cells=[]
    for name in manifest['models']:
        p=np.load(OUT/'frozen'/name/'prediction_1440.npy')[:288]
        row=dict(model=name,**dict(zip(METRICS,metrics(y,p))))
        row['fidelity']=manifest['models'][name]['kind'];rows.append(row)
        for start in range(0,24,6):
            m=(dates.dt.hour>=start)&(dates.dt.hour<start+6)
            segments.append(dict(model=name,segment=f'clock_{start:02}-{start+6:02}',n=int(m.sum())*30,**diagnostics(y[m],p[m])))
        for low,high,label in [(0,3e5,'truth_below_300k'),(3e5,1e6,'truth_300k_to_1m'),(1e6,np.inf,'truth_at_least_1m')]:
            m=(y>=low)&(y<high)
            segments.append(dict(model=name,segment=label,n=int(m.sum()),**diagnostics(y[m],p[m])))
        for c in range(30):cells.append(dict(model=name,cell=frame.columns[c+1],**dict(zip(METRICS,metrics(y[:,c],p[:,c])))))
        diagnostic=pd.DataFrame(p,columns=frame.columns[1:])
        diagnostic.insert(0,frame.columns[0],frame.iloc[:,0].to_numpy())
        diagnostic.to_csv(folder/f'SUNDAY_DIAGNOSTIC_ONLY_{name}.csv',index=False,float_format='%.10f')
    scores=pd.DataFrame(rows);scores.to_csv(folder/'sunday_scores.csv',index=False)
    pd.DataFrame(segments).to_csv(folder/'sunday_segments.csv',index=False);pd.DataFrame(cells).to_csv(folder/'sunday_cells.csv',index=False)
    weekday=pd.read_csv(OUT/'frozen/weekday_scores.csv')
    joined=scores.merge(weekday,on='model',suffixes=('_Sunday','_weekday'))
    joined.to_csv(folder/'weekday_vs_sunday.csv',index=False)
    r36=next(r for r in rows if r['model']==PRIMARY)
    old_official=[dict(model='R30_OFFICIAL',MAE=430505.3302,RMSE=865587.7932,MAPE=37.7212,MAPE_ge_300000=31.4184,MAPE_ge_1000000=26.1219),
        dict(model='R36_OFFICIAL',MAE=430236.7161,RMSE=865266.4184,MAPE=37.6731,MAPE_ge_300000=31.4132,MAPE_ge_1000000=26.1280)]
    best={k:min(rows,key=lambda r:r[k])['model'] for k in METRICS}
    write(result_file,dict(protocol='weekday-to-Sunday same-clock retrospective transfer, NOT forward backtest',
        primary=PRIMARY,scores=rows,best_per_metric_descriptive_only=best,official_scores_separate=old_official,
        exact_original_full_fusion_comparison_completed=False,submission=False,
        local_environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__),
        no_tuning_after_sunday_scoring=True,diagnostic_csv_rows=288))
    selected=[r for r in rows if r['model'] in LABELS]
    notes='''# Cell30 R41：工作日训练、整天周日留出对照

本轮已完成工作日重训和冻结后一次性评分。周一至周五 1,438 行作为训练数据，周日 288 行不参与训练、归一化、早停、门控拟合或新一轮参数选择。全部方法使用相同协议；没有向官网提交。

## 这个试验实际检验什么

周日是 2024-12-01，工作日是之后的 12-02 至 12-06。完整周日之前只有两行历史，无法进行完整的正向预测回测。本轮按要求留出整天周日，使用工作日末尾历史生成午夜起的一天预测，再按相同钟点与周日比较。它是**逆时间留出、日内形状迁移试验**，不是以周日前历史预测周日，也不是官网分数估计。

周五最后两个钟点缺失，使用周一至周四对应钟点的均值补充输入，绝不作为训练标签。预测第 1–288 点对应周日 00:00–23:55，第 289 点不计分。所有模型均固定日内时间编码，不引入工作日训练无法识别的周末参数。

## 与旧方案的复现程度

- Chronos-2 和 TimesFM-3 使用归档的精确权重版本及校验值，重新读取工作日历史进行预测；原始和 log1p 两种形式各自生成。
- 两种 LSTM 从随机权重重训，种子 42/1903；小型网络固定 2,000 步，多尺度网络固定 600 步，训练步数没有根据周日选择。
- 早期双专家核心复现原先的两个模型分位数中点融合，但它不等于完整 early final_fusion。
- **R30/R36/R38 是结构对照，不能冒称原提交模型的完整复现。** R30 的原 R11 基座替换为双专家核心，R36 缺少原 Toto/R11 级联，改用本轮重算的专家池，R38 在这个新基座上重拟合。旧拟合权重用过周日，因此不直接复用。
- 门控训练只用已经完成的工作日预测窗口 [576,865)、[865,1154)，排除被预测的小区分组；576 冷启动，865 仅可使用第一个窗口。最终门控用两个窗口。新门控不使用周日标签，但模型结构本身来自已看过这段历史的研究，因此仍不能称为全新盲测。

## 同一周日上的五项绝对误差

数值越小越好；后三项为评分函数返回的百分数数值，不是改善幅度。

'''
    notes+=render_table(selected)+'\n\n全部单专家结果见 `evaluation/sunday_scores.csv`。分时段、真实流量段和逐小区结果另存为 `sunday_segments.csv`、`sunday_cells.csv`。真实流量分段仅用于评分诊断，未作为门控输入。\n\n'
    notes+='## 描述性最低值\n\n'
    for metric,model in best.items():
        value=next(r[metric] for r in rows if r['model']==model)
        notes+=f'- {metric}：{LABELS.get(model,model)}，{value:,.4f}。\n'
    notes+='\n这些是一次性比较结果，不会据此继续反复调周日或自动替换官网候选。只有一个周日，无法判定对未见周末的稳定性。\n\n## 先前官网分数（不同日期，单独保存）\n\n'
    notes+=render_table(old_official)+'\n\n官网目标是之后的周六，不能把本表和周日误差相减作为模型提升。\n\n'
    notes+='''## 复现与检查

脚本位于 `../portal_routes_20261031/`：

1. `round41_prepare.py` 隔离工作日与周日；仅将 weekday 文件传至训练端。
2. `round41_neural.py` 在 GPU 上重训，依赖本目录归档的 `small_lstm.py`、`legacy_lstm.py`（通过 `PYTHONPATH` 引入）；`round41_foundation.py` 重算固定专家。GPU 环境版本见 `gpu_environment.json`。
3. `round41_fit.py` 只读取 weekday 文件与本轮预测，保存所有拟合层与冻结预测。
4. `round41_evaluate.py` 在冻结完成后读取 Sunday 文件，一次性评估；已有结果时拒绝重新评分。
5. `py -3.13 -m unittest test_round41_weekday -v` 检查周日扰动不影响输入、训练标签边界、第 289 步季节滞后和指标一致性。12 个 LSTM 权重均已通过重新加载预测一致性检查。

环境、训练步数和种子保存在各 `complete.json`，门控参数在 `frozen/fitted_layers.json`，冻结预测在 `frozen/`。`evaluation/SUNDAY_DIAGNOSTIC_ONLY_*.csv` 是 288 行周日诊断文件，**不是参赛 CSV**。
'''
    (OUT/'README.md').write_text(notes,encoding='utf-8')
    print(scores.to_string(index=False));print('DESCRIPTIVE_BEST',json.dumps(best));print('REPORT',OUT/'README.md')


if __name__=='__main__':main()
