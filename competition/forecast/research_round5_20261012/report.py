"""Validate artifacts, recompute scores and execute a compact experiment notebook."""
from pathlib import Path
import importlib.metadata as md
import sys
import tempfile
import numpy as np
import pandas as pd
import nbformat as nbf
from nbclient import NotebookClient
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpecManager
from methods import HERE,ROOT,Cache,generate,load_cell217,read,save,sha,row,score_flat,METRICS
from run import lora


def reproduce(origin,names,formulas,cache,values,plan):
    # Linux and Windows NumPy exp can differ by a few float64 ulps. Preserve
    # frozen server code; allow only numerical roundoff in this local checker.
    needed=set(n for n in names if n in plan['candidate_names'])
    for n in names:
        if n in formulas:needed.update(formulas[n]['members'])
    base,preds,meta=generate(values[:origin].copy(),origin,[n for n in plan['candidate_names'] if n in needed],cache,plan)
    prior,lbase,_=lora(origin)
    np.testing.assert_allclose(base,lbase,rtol=1e-14,atol=1e-8)
    for n in names:
        if n in formulas:
            f=formulas[n]
            pred=np.mean([preds[k] for k in f['members']],axis=0)
            if f['lora_delta']:pred=pred+prior-base
            preds[n]=np.clip(pred,0,None)
    return base,{n:preds[n] for n in names},meta,prior

plan=read(HERE/'plan.json');frozen=read(HERE/'run1/frozen.json')
for n,d in frozen['hashes'].items():assert sha(HERE/n)==d,n
assert sha(ROOT/'data/cell_217_train.csv')==frozen['data_sha256']
for n,d in frozen['round4_sources_sha256'].items():assert sha(ROOT/'research_round4_20261012'/n)==d,n
train,test,cols,values=load_cell217(ROOT/'data')
reports={s:read(HERE/f'run1/{s}.json') for s in ['screen','confirm','audit']}
cache=Cache(sha(ROOT/'data/cell_217_train.csv'))
rows=[]
for stage,r in reports.items():
    origin=r['origin']
    path=HERE/f'run1/{stage}_predictions.npz'
    assert sha(path)==r['prediction_sha256']
    arr=np.load(path,allow_pickle=False)
    names=[x['name'] for x in r['rows']]
    base,reproduced,_,_=reproduce(origin,names,frozen['formulas'],cache,values,plan)
    np.testing.assert_allclose(base,arr['base'],rtol=1e-12,atol=1e-7)
    actual=values[origin:origin+289]
    for x in r['rows']+[r['prior_lora']]:
        name=x['name'];prediction=arr[name if name!='prior_lora' else 'prior_lora']
        if name!='prior_lora':np.testing.assert_allclose(reproduced[name],prediction,rtol=1e-12,atol=1e-7)
        scores=score_flat(actual,prediction)
        np.testing.assert_allclose([scores[m] for m in METRICS],[x['score'][m] for m in METRICS],rtol=1e-12)
        for metric in METRICS:
            rows.append({'stage':stage,'origin':origin,'method':name,'metric':metric,'reference':r['reference'][metric],
                         'value':scores[metric],'gain_percent':100*(1-scores[metric]/r['reference'][metric]),
                         'wins':x['wins'],'passes_gate':x['passes_gate']})
    g=read(HERE/f'gpu/{origin}.json')
    assert g['source_sha256']==sha(HERE/'export_gpu.py') and g['plan_sha256']==sha(HERE/'plan.json')
    assert g['fresh_baseline_max_abs_difference']==0
    assert g['prediction_sha256']==sha(HERE/f'gpu/{origin}.npz')
# Check that changing unseen labels cannot change any screen prediction.
names=[r['name'] for r in reports['screen']['rows']]
_,before,_,_=reproduce(576,names,frozen['formulas'],cache,values,plan)
poison=values.copy();poison[576:]=1e12
_,after,_,_=reproduce(576,names,frozen['formulas'],cache,poison,plan)
for n in names:np.testing.assert_array_equal(before[n],after[n])
stress=read(HERE/'extension/1439.json')
sp=np.load(HERE/'extension/1439_predictions.npz',allow_pickle=False)
for field,key in [('candidate','candidate'),('smooth_clock','smooth_clock'),('lora','lora')]:
    x=stress[field];s=score_flat(values[1439:],sp[key])
    np.testing.assert_allclose([s[m] for m in METRICS],[x['score'][m] for m in METRICS],rtol=1e-12)
    for m in METRICS:
        rows.append({'stage':'stress','origin':1439,'method':x['name'],'metric':m,'reference':stress['reference'][m],
                     'value':s[m],'gain_percent':100*(1-s[m]/stress['reference'][m]),'wins':x['wins'],'passes_gate':x['passes_gate']})
extension_complete=(HERE/'extension/1728.json').exists()
for origin in [1439]+([1728] if extension_complete else []):
    e=read(HERE/f'extension/{origin}.json');fit=read(HERE/f'extension/{origin}_fit.json')
    assert sha(HERE/f'extension/{origin}_predictions.npz')==e['prediction_sha256']
    assert sha(HERE/f'extension/{origin}_fit.json')==e['fit_report_sha256']
    assert fit['code_sha256']==sha(HERE/'extend_champion.py') and fit['training']['steps']==100
    for n,d in fit['adapter_files'].items():assert sha(HERE/'extension'/n)==d
    assert e['reload_max_abs_difference']==0
old=ROOT/'results/cell_217_candidate.csv'
assert sha(old)=='98ae32a61b4e54064b23f91c0c268063a6f083533a07983b1348ff5e29f2abbc'
if extension_complete:
    final=read(HERE/'extension/1728.json')
    csv=HERE/'extension'/final['candidate_file']
    assert sha(csv)==final['candidate_sha256']
    frame=pd.read_csv(csv,parse_dates=['timestamp'])
    assert list(frame.columns)==['timestamp']+cols
    assert frame.timestamp.equals(test.timestamp) and frame.shape==(289,218)
    p=np.load(HERE/'extension/1728_predictions.npz',allow_pickle=False)
    np.testing.assert_allclose(frame[cols].to_numpy(),p['candidate'],rtol=1e-12,atol=1e-7)
    assert np.isfinite(p['candidate']).all() and (p['candidate']>=0).all()
    original=pd.read_csv(old)
    original_values=original[cols].to_numpy()
    final_base_diff=float(np.max(np.abs(p['base']-original_values)))
    final_base_matches_legacy=bool(np.allclose(p['base'],original_values,rtol=1e-10,atol=.01))
    legacy_difference={
        'same_full_prediction':final_base_matches_legacy,
        'max_absolute_difference':final_base_diff,
        'relative_difference_percentiles':np.percentile(100*(p['base']/original_values-1),[0,50,100]).tolist(),
        'legacy_recipe':'try_plans.py PAST[test] uses calendar dates Dec3,4,5,6',
        'aligned_reference_recipe':'lstm_lab/external.py calibration uses matured origins288,576,864,1152',
        'baseline_description':'Recreated aligned fusion benchmark, not byte/numerically identical to legacy candidate CSV',
        'interpretation':'Backtest gains do not estimate the change in hidden scores between the two candidate CSVs.',
        'source_hashes':{str(p):sha(p) for p in [ROOT/'try_plans.py',ROOT.parent/'lstm_scratch/lstm_lab/external.py',old]}}
    save(HERE/'legacy_baseline_difference.json',legacy_difference)
comparison=pd.DataFrame(rows)
comparison.to_csv(HERE/'comparison.csv',index=False,encoding='utf-8-sig')
champion=frozen['champion']
means=comparison[comparison.stage!='stress'].groupby('method').gain_percent.mean().to_dict()
summary={'champion':champion,'primary_folds':3,'primary_mean_gain_percent':means[champion],
         'previous_lora_mean_gain_percent':means['prior_lora'],
         'stress_gain_percent':100*(1-stress['candidate']['relative_mean']),
         'stress_passes_gate':stress['candidate']['passes_gate'],'full_candidate_created':extension_complete,
         'original_candidate_unchanged':True,'submitted':False,'history_is_exposed':True,
         'benchmark':'recreated aligned fusion; differs from legacy full candidate calibration',
         'new_candidate_status':'experimental, not a verified replacement for legacy CSV',
         'primary_windows_overlap_by_one_row':True,'stress_overlaps_audit_by_two_rows':True,
         'gpu_zero_shot_seconds':sum(read(HERE/f'gpu/{o}.json')['seconds'] for o in [576,864,1152]),
         'extension_fit_seconds_including_load':sum(read(HERE/f'extension/{o}_fit.json')['seconds_including_model_load'] for o in [1439]+([1728] if extension_complete else [])),
         'claim':'Small exploratory historical gain; no evidence of class rank or independent out-of-sample significance.'}
save(HERE/'summary.json',summary)
verification={'source_hashes':True,'data_hash':True,'prediction_hashes':True,'cpu_forecasts_reproduced':True,
              'metrics_recomputed':True,'future_poison_invariance':True,'saved_adapter_repeat_exact':True,
              'original_candidate_unchanged':True,'final_csv_validated':extension_complete,
              'legacy_baseline_equivalence':final_base_matches_legacy if extension_complete else None,
              'legacy_difference_documented':extension_complete,
              'final_reference_matches_original_max_abs':final_base_diff if extension_complete else None}
save(HERE/'verification.json',verification)
save(HERE/'local_versions.json',{n:md.version(n) for n in ['numpy','pandas','nbformat','nbclient','torch']})

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
screen=comparison[(comparison.stage=='screen')&comparison.method.isin(plan['candidate_names'])]
matrix=screen.pivot(index='method',columns='metric',values='gain_percent').reindex(index=plan['candidate_names'],columns=METRICS)
fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
limit=max(1,abs(matrix.to_numpy()).max())
im=ax.imshow(matrix.to_numpy(),cmap='RdYlGn',vmin=-limit,vmax=limit,aspect='auto')
ax.set_xticks(range(5),METRICS);ax.set_yticks(range(5),['Adaptive blend','Smoothed clock','Traffic-bin calibration','15-minute Chronos','Total-volume anchor'])
for i in range(5):
    for j in range(5):ax.text(j,i,f'{matrix.iloc[i,j]:+.3f}%',ha='center',va='center',fontsize=9)
ax.set_title('Screen fold: relative error reduction (positive is better)')
fig.colorbar(im,ax=ax,label='Relative reduction (%)')
fig.savefig(HERE/'screen_metric_tradeoffs.png',dpi=170);plt.close(fig)

path=HERE/'output/jupyter-notebook/complementary-forecasts.ipynb'
nb=nbf.read(path,as_version=4);m=nbf.v4.new_markdown_cell;c=nbf.v4.new_code_cell
nb.cells=[
m('''# 五项均衡：互补预测方案逐项验证

目标：在已完成的 Chronos-2 LoRA 基础上，测试五种互补方案并形成固定组合。基准始终为原 Chronos-2 + TimesFM-3 融合配方的**对齐回测重建版本**。

**结论：平滑时刻修正可与 LoRA 叠加，但收益仍小。** 原始文件不覆盖；新候选单独保存，未提交。全部历史窗口曾用于研究，不能视为新的独立测试集。'''),
c('''from pathlib import Path
import json,sys
import numpy as np,pandas as pd
from IPython.display import display,Image
R=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'summary.json').exists() and (p/'methods.py').exists())
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
np.random.seed(20261012)
summary=read(R/'summary.json');plan=read(R/'plan.json')
comparison=pd.read_csv(R/'comparison.csv')
display(summary)
print('改善%=100×(1−新误差/原误差)，正数为改善。五项比值均值是内部标准，不是官方总分。')'''),
m('''## 先登记，再逐项尝试

1. 自适应融合：使用成熟历史预测误差，计算每个小区的模型相对表现，向 50/50 权重收缩。
2. 平滑时刻修正：13 点三角窗口平滑校准系数，原系数与平滑系数各占一半。
3. 流量分段校准：按预测流量分成四段，以五指标归一化损失的凸近似学习缩放，向 1 收缩 75%。
4. 15 分钟预测：连续三点取均值后重新运行同一 Chronos；按历史时段内形状还原并小比例融合。
5. 总流量约束：重新预测全部小区的总量，限制修正幅度后混入 10%。

每个方向只固定一个配置。首折失败即停止该分支；通过分支才进入后续折。首折仅平滑修正通过，因此未形成“两种新方向平均”；实际组合为平滑修正加上一轮固定 LoRA 增量。组合在后两折评分之前冻结，不在确认折失败后另选赢家。'''),
c('''display(plan)
screen=comparison[comparison.stage=='screen'].groupby('method').agg(mean_gain_percent=('gain_percent','mean'),wins=('wins','first'),passes_gate=('passes_gate','first'))
display(screen.round(6))
display(Image(filename=str(R/'screen_metric_tradeoffs.png')))'''),
m('''## 逐折结果与“择长补短”

组合公式为 `smooth + (LoRA_mix − original)`。平滑校准减少逐时刻修正的抖动，LoRA 提供独立的参数适配增量。它们的互补性必须由后续窗口评分验证，不能仅凭单项训练损失推断。

门槛：五项误差比值均值 < 1、至少三项严格改善、任意一项退步 ≤ 2%。下面表格分开列出原 LoRA、单独平滑、组合，避免把不同窗口混为一项结果。'''),
c('''display(comparison[comparison.stage!='screen'].pivot_table(index=['stage','method'],columns='metric',values='gain_percent').round(6))
primary=comparison[comparison.stage!='stress'].groupby(['method','stage']).gain_percent.mean().unstack()
display(primary.round(6))'''),
m('''## 额外历史检验与完整候选

固定组合通过三折后，用 origin=1439 再训练同一 100 步 LoRA 配置并检验；通过才用全部 1728 点拟合。该额外窗口从 22:55 开始，与主要 23:00 起点不同，并与上一窗口重叠两行，不能称为独立审计。主要相邻窗口也各有一行重叠。

保存后在独立进程重新加载适配器两次，显式 float32、eval、关闭 autocast，要求预测完全一致再评分。完整候选只有预测，没有官方隐藏标签或排名。'''),
c('''# 旧CSV与本轮完整基线的校准历史不同，不能混为同一个预测文件。
display(read(R/'legacy_baseline_difference.json'))
print('回测改善只针对本轮对齐基线；新CSV为实验候选，不是已验证优于旧CSV的替换件。')'''),
c('''display(read(R/'extension/1439.json'))
if summary['full_candidate_created']:
    final=read(R/'extension/1728.json')
    display(final)
    print('新候选：',R/'extension'/final['candidate_file'])
print('原文件仍保留，未提交。')'''),
m('''## 复现、数据边界与资源

CPU 方法只接收历史前缀；统计误差只来自已经成熟的旧预测。分段使用预测值而非未来真实流量。将未来标签全部改成极大值后，各候选预测必须不变。

GPU 聚合预测复用原模型，无新增下载和依赖。新方向只做推理；额外窗口和完整数据各训练一次既定 LoRA（rank=8、alpha=16、学习率 1e-5、100 步、seed=20261012）。

在项目现有解释器下运行 `python report.py` 可校验下载后的源文件、预测、适配器与 CSV，并执行本 notebook。服务器重新运行请使用新的输出目录或副本，避免覆盖冻结实验：先 `export_gpu.py`，依次 `run.py screen/confirm/audit`，通过后再分别运行 `extend_champion.py fit/score --origin 1439` 和 `1728`。GPU 解释器及 vendor 位置与上一轮一致。'''),
c('''display(read(R/'verification.json'))
display(read(R/'local_versions.json'))
for o in [576,864,1152]:
    x=read(R/f'gpu/{o}.json')
    print('GPU inference',o,'seconds=',round(x['seconds'],3),'new_training=',x['new_training'])
assert all(read(R/'verification.json')[k] for k in ['source_hashes','metrics_recomputed','future_poison_invariance','original_candidate_unchanged'])'''),
m('''## 依据与限制

[AutoGluon Chronos 官方文档](https://auto.gluon.ai/stable/tutorials/timeseries/forecasting-chronos.html)支持探索模型融合，并提示短历史微调可能过拟合。[ISP 流量预测研究](https://arxiv.org/abs/2511.17529)研究了聚合层级和时间分辨率，但使用 40 周数据和 TTM；本实验不是其复现。

这里只有约六天数据、一个固定 LoRA 种子和多次暴露的历史窗口。亚千分之一的改善应视为小幅探索性收益；不能推断班级第一、统计显著或隐藏测试稳定收益。失败方向只是本次固定配置未通过，不等于整个方法家族无效。''')]
nb.metadata['kernelspec']={'display_name':'AIE1903','language':'python','name':'aie1903-r5'}
nbf.validate(nb);nbf.write(nb,path)
with tempfile.TemporaryDirectory() as tmp:
    spec=Path(tmp)/'aie1903-r5';spec.mkdir()
    save(spec/'kernel.json',{'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'AIE1903','language':'python'})
    client=NotebookClient(nb,timeout=180,kernel_name='aie1903-r5',resources={'metadata':{'path':str(HERE)}})
    client.km=AsyncKernelManager(kernel_name='aie1903-r5',kernel_spec_manager=KernelSpecManager(kernel_dirs=[tmp]))
    client.execute(cleanup_kc=True)
nb.metadata['kernelspec']={'display_name':'Python 3 (experiment interpreter)','language':'python','name':'python3'}
nbf.validate(nb);nbf.write(nb,path)
print(summary)
print('VALIDATION_COMPLETE_AND_NOTEBOOK_EXECUTED',path)
