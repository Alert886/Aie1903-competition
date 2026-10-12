from pathlib import Path
import json,html
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat as nbf
from research.common import ROOT,BASE,Data,read_json,write_json,metrics,decision,METRICS
from step_experiment import OUT,source_hash

def main():
    final=ROOT/'runs/final';out=ROOT/'reports';out.mkdir(exist_ok=True)
    data=Data();result=read_json(final/'complete.json');selected=result['selected'];scores=pd.read_csv(final/'scores.csv')
    boot=read_json(final/'bootstrap.json');intervals=pd.DataFrame([{'reference':r['reference'],'origin':r['origin'],
        'lower':r['mean_gain_percent_ci95'][0],'upper':r['mean_gain_percent_ci95'][1],
        'resample_positive_fraction':r['resample_positive_fraction']} for r in boot])
    intervals.to_csv(out/'uncertainty.csv',index=False)
    y=data.values[1439:1728];ref=metrics(y,np.load(BASE/'runs/main/reference/fusion_1439.npy'))
    pure=metrics(y,np.load(final/'lstm_1439.npy'))
    slices=pd.read_csv(ROOT/'runs/diagnostics/slices.csv');contribution=pd.read_csv(ROOT/'runs/diagnostics/mape_contributions.csv')
    low=contribution.query('origin==1439 and true_volume_bin==0').iloc[0]
    mechanisms=pd.read_csv(ROOT/'runs/mechanism/controlled_comparison.csv')
    controls=[]
    for target in ['MAE','RMSE','MAPE','low_flow_MAPE','relative_mean']:
        pivot=mechanisms.pivot(index='updates',columns='config',values=target)
        for steps in pivot.index:
            controls.append({'metric':target,'updates':steps,'sqrt_minus_log':pivot.loc[steps,'sqrt_q40']-pivot.loc[steps,'log_q40']})
    pd.DataFrame(controls).to_csv(out/'target_transform_effect.csv',index=False)
    history_rows=[]
    for p in OUT.glob('*/seed42/*/history.json'):
        origin=int(p.parent.name)
        if origin not in [720,864,1008]:continue
        reference=metrics(data.values[origin:origin+289],np.load(BASE/f'runs/main/reference/fusion_{origin}.npy'))
        for r in read_json(p):
            if 'scores' in r:history_rows.append({'config':p.parents[2].name,'origin':origin,'step':r['step'],
                'relative_mean':decision(r['scores'],reference)['relative_mean'],'loss':r['mean_train_loss']})
    history=pd.DataFrame(history_rows);history.to_csv(out/'learning.csv',index=False)
    summary={'diagnosis':{'mape_increase_points':float(low.total_map_error_delta_points),
        'low_flow_net_contribution_fraction':float(low.share_of_signed_change),'low_flow_threshold':100000},
        'selected':selected,'validation':{k:v for k,v in result.items() if k!='selected'},
        'pure_lstm_stress':{'scores':pure,'decision':decision(pure,ref)},
        'bootstrap_intervals_cross_zero':int(((intervals.lower<=0)&(intervals.upper>=0)).sum()),
        'benchmark':read_json(final/'benchmark.json'),'cumulative_gpu_stage_hours':sum(read_json(BASE/'runs/main/budget.json')['charged_seconds'].values())/3600,
        'new_gpu_stage_hours':(sum(read_json(BASE/'runs/main/budget.json')['charged_seconds'].values())-read_json(ROOT/'runs/budget_start.json')['charged_seconds'])/3600,
        'model_source_sha256':source_hash(),'data':data.fingerprint,'submitted':False}
    write_json(out/'summary.json',summary)
    fig,ax=plt.subplots(figsize=(9,3.7));d=contribution.query('origin==1439')
    ax.bar(['<100k','100k–300k','300k–1m','1m–3m','>=3m'],d.map_error_delta_points,color='#4267a8')
    ax.set_ylabel('Contribution to MAPE increase (percentage points)');ax.set_title('97.2% of net MAPE regression comes from true flow below 100k')
    ax.axhline(0,color='black',lw=.7);fig.tight_layout();fig.savefig(out/'regression.png',dpi=160);plt.close(fig)
    merged=scores.merge(intervals,on=['reference','origin']);fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,label in zip(axes,['aligned_original','enhanced_frozen']):
        d=merged[merged.reference==label];positions=np.arange(len(d))
        ax.errorbar(positions,d.mean_gain_percent,yerr=[d.mean_gain_percent-d.lower,d.upper-d.mean_gain_percent],fmt='o',capsize=4,color='#167f68')
        ax.axhline(0,color='black',lw=.8);ax.set_xticks(positions,d.origin.astype(str));ax.set_xlabel('Forecast origin index')
        ax.set_ylabel('Mean relative error reduction (%)');ax.set_title(label+' / descriptive 95% block intervals')
    fig.tight_layout();fig.savefig(out/'stability.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    for name,group in mechanisms.groupby('config'):
        axes[0].plot(group.updates,group.MAPE,'o-',label=name);axes[1].plot(group.updates,group.RMSE,'o-',label=name)
    for ax,label in zip(axes,['MAPE (%)','RMSE']):ax.set_xlabel('Optimizer updates');ax.set_ylabel(label);ax.legend()
    fig.suptitle('Controlled transform / update-count intervention; exposed history, three seeds')
    fig.tight_layout();fig.savefig(out/'controlled.png',dpi=160);plt.close(fig)
    display=scores.copy();display['start']=display.origin.map(lambda o:str(data.timestamps[o]));display.to_csv(out/'validation.csv',index=False)
    headline='六个原基线窗口、四个新版基线窗口全部通过预先登记的均衡标准；收益仍小，尚不能保证隐藏测试。'
    body='<h1>LSTM 退步诊断与跨区间稳健融合</h1><p><strong>'+headline+'</strong></p>'
    body+='<h2>上一轮为什么变差</h2><p>最新一版原始 LSTM 的 MAPE 比前一版高 4.7099 个百分点；真实流量低于 10 万的点贡献了净增量的 97.235%。这是误差分解，不是“97% 小区都变差”。平方根分支偏向降低大流量绝对误差，对低流量相对误差更不利。</p><img src="regression.png">'
    body+='<p>相同训练轮数并不等于相同训练量：旧对数模型在开发折的最佳更新数为 246、163、408，正式全量重训两轮却是 814 次。为区分变换和训练时长，以下对照固定数据、网络、三个种子、采样器与优化器，仅改变目标变换与更新数；只作解释，未据此重新选择融合方案。</p>'
    body+=mechanisms[['config','updates','MAE','RMSE','MAPE','low_flow_MAPE','relative_mean']].to_html(index=False,float_format=lambda x:f'{x:.5f}')+'<img src="controlled.png">'
    body+='<p>在相同 652 次更新下，对数目标 MAPE 为 46.10%，平方根目标为 55.96%；后者 RMSE 反而更低。旧对数 652 步和旧平方根 978 步的预测均逐元素复现，排除了此对照中的数据/实现错配。增加更新次数时 MAE、RMSE 变差，但 MAPE 改善，不能把所有退步概括为训练太久。最终方案同时改变训练选择和融合修正方式，不能把全部收益归因于单个机制。</p>'
    body+='<h2>冻结后的方案</h2><p>共享 LSTM 保持 256 隐藏维、两层；采用 log1p 目标、0.4 分位数主损失和 0.25 倍训练期尺度归一化五指标辅助损失。三个种子均固定 300 次更新，完全从随机权重训练。外部预测不进入 LSTM 训练。</p>'
    body+='<pre>d = clip(log1p(LSTM) - log1p(原方案), -log(1.5), log(1.5))\n最终预测 = expm1(log1p(原方案) + 0.1 * d)</pre><p>这不是普通的 90%/10% 算术平均。即使 LSTM 与原方案分歧很大，对“预测值加一”的改动也限制在约 -3.97% 到 +4.14%。</p>'
    body+='<h2>逐区间表现</h2><p>正数代表误差下降。通过条件：五指标相对误差平均下降、至少三项改善、单项退步不超过 2%。因此“通过”不代表每项指标都更好。只用 720、864、1008 选型，冻结后扩展到 576、1152；1439 是已曝光历史压力检验。新版 LoRA + 平滑缓存只在四个历史起点可用，沿用相同参数，没有重调。</p>'
    body+=display[['reference','start','role','mean_gain_percent','wins','passes',*[k+'_gain_percent' for k in METRICS]]].to_html(index=False,float_format=lambda x:f'{x:.4f}')+'<img src="stability.png">'
    body+='<p>区间彼此重叠、历史已曝光；不能当作六个独立样本或新盲测。上图为 2 小时时间块、2000 次配对重采样的描述性区间，部分跨 0；没有修正多次选型偏差。它支持“本次多个窗口的点估计都改善”，不证明未来必胜。平均改善不是官方综合分，也不是旧提交 CSV 的隐藏成绩增益。</p>'
    body+='<h2>成本与交付</h2>'+f'<p>新增三成员 LSTM 与融合修正的完整 217×289 预测中位数 {summary["benchmark"]["median_seconds"]:.4f} 秒；原大模型推理需另外执行。本轮 GPU 阶段占用 {summary["new_gpu_stage_hours"]:.3f} 小时。独立 LSTM 在重复历史上仍比原对齐基线差 {100*(summary["pure_lstm_stress"]["decision"]["relative_mean"]-1):.2f}%，它的价值是补充信息，而非独立取代原方案。</p>'
    body+='<p><a href="../runs/final/enhanced_frozen_candidate.csv">新版基线融合候选 CSV</a> · <a href="../runs/final/aligned_original_candidate.csv">原对齐基线融合候选 CSV</a> · <a href="../output/jupyter-notebook/robust-fusion.ipynb">已执行 Notebook</a> · <a href="../diagnose.py">诊断计算</a> · <a href="../finalize.py">评分与区间计算</a></p><p>候选已验证，旧文件保留，比赛未提交。数据及代码哈希、配置、随机种子、失败结果均随项目保存。</p>'
    (out/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>LSTM 稳健融合</title><style>body{font:16px system-ui;line-height:1.65;max-width:1250px;margin:32px auto;padding:0 20px;color:#182233}table{border-collapse:collapse;font-size:12px}td,th{padding:7px;border:1px solid #ddd}img{max-width:100%}pre{padding:16px;background:#f2f5f8}a{color:#1265b0}</style>'+body,encoding='utf-8')
    path=ROOT/'output/jupyter-notebook/robust-fusion.ipynb';nb=nbf.read(path,as_version=4);m=nbf.v4.new_markdown_cell;c=nbf.v4.new_code_cell
    nb.cells=[m('# LSTM 退步诊断与跨区间稳健融合\n\n'+headline+'历史数据均已曝光，严格区分开发选择、冻结后扩展检验与解释性对照。'),
    c("from pathlib import Path\nimport sys,json\nimport numpy as np\nimport pandas as pd\nfrom IPython.display import display,Image\nROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'training_plan.json').exists())\nsys.path.insert(0,str(ROOT))\nfrom research.common import Data,read_json,sha\nfrom step_experiment import OUT,source_hash\nS=read_json(ROOT/'reports/summary.json')\nD=Data()\nprint('新方案：',S['selected']['config']['name'],'固定更新',S['selected']['steps'],'种子',S['selected']['seeds'])"),
    m('## 1. 先复现退步，再找原因\n\n逐点计算绝对百分比误差的变化，按真实流量区间分解；各区间贡献之和必须等于总 MAPE 变化。真实值分组仅作诊断，不用在正式预测时选择模型。'),
    c("contrib=pd.read_csv(ROOT/'runs/diagnostics/mape_contributions.csv')\ndisplay(contrib.query('origin==1439'))\na=contrib.query('origin==1439')\nassert abs(a.map_error_delta_points.sum()-a.total_map_error_delta_points.iloc[0])<1e-9\ndisplay(Image(filename=str(ROOT/'reports/regression.png')))"),
    m('## 2. 对照目标变换与训练量\n\n每轮训练的窗口数量随历史增长，所以固定轮数并不控制更新次数。解释性试验固定数据、网络、三个种子与采样顺序，比较 log1p/sqrt 在 300、652、978 次更新的表现。这些历史诊断在候选冻结后执行，不用于改变方案。'),
    c("display(pd.read_csv(ROOT/'runs/mechanism/controlled_comparison.csv').round(5))\ndisplay(read_json(ROOT/'runs/mechanism/verification.json'))\ndisplay(Image(filename=str(ROOT/'reports/controlled.png')))"),
    m('## 3. 冻结方案与有界相对修正\n\n使用 log1p 分位数损失加训练期归一化五指标辅助损失，三个种子各 300 次更新。修正 `d = clip(log1p(L)-log1p(F), ±log(1.5))`，最终 `expm1(log1p(F)+0.1*d)`。修正幅度受限，避免 LSTM 在低流量点的异常分歧损伤原方案。'),
    c("from blend_ops import transform\nf=np.array([[100.]])\nl=np.array([[300.]])\nprint('原预测100，LSTM预测300，有界融合后：',transform(f,l,'log_ratio_clipped',.1).item())\nprint('预测加一的幅度上限(%)：',100*(1.5**.1-1))\ndisplay(S['selected'])"),
    m('## 4. 逐折选择而非只看平均\n\n四种训练目标、五个更新检查点；融合只比较两种形式及四个权重。前两配置在三个种子上验证，再按最差开发折的表现选择。每个开发折必须平均改善、至少三项改善、单项退步不超过 2%。完整失败结果也保留。'),
    c("rows=read_json(ROOT/'runs/steps/screening.json')\ndisplay(pd.DataFrame([{'config':r['config']['name'],'steps':r['steps'],'mode':r['mode'],'weight':r['weight'],'pass':r['strict_pass'],'worst_ratio':r['worst_origin_ratio']} for r in rows]).head(15))\nfrozen=read_json(OUT/'frozen.json')\nassert frozen['source_sha256']==source_hash()\nfor path,h in frozen['evidence'].items(): assert sha(ROOT/path)==h\nprint('冻结证据核验通过；扩展数据未参与选择。')"),
    m('## 5. 冻结后扩展与新版原方案\n\n576、1152 是本轮选型之外的扩展起点，1439 为早已公开的历史压力检验。所有区间仍来自同一份短历史且互相重叠，不是独立新样本。新版原方案采用同一权重迁移，没有额外拟合。'),
    c("display(pd.read_csv(ROOT/'reports/validation.csv').round(5))\ndisplay(S['validation'])\ndisplay(Image(filename=str(ROOT/'reports/stability.png')))"),
    m('## 6. 点估计改善不等于统计上确定\n\n把所有小区一起按 24 个时间点（2 小时）成块重采样 2000 次，比较相同样本上的相对误差。部分描述性区间仍跨 0，且这里没有修正多次选型偏差，不能将结果外推成隐藏测试保证。'),
    c("display(pd.read_csv(ROOT/'reports/uncertainty.csv').round(5))\nprint('跨0区间数：',S['bootstrap_intervals_cross_zero'])\nprint('独立LSTM历史相对误差：',S['pure_lstm_stress']['decision']['relative_mean'])"),
    m('## 7. 推理、成本与验证\n\nLSTM 从零训练，不使用教师预测。速度只包括三成员 LSTM 与融合操作，原大模型仍需另行推理。代码、权重和候选校验后再交付，不自动提交比赛。'),
    c("display(S['benchmark'])\nprint('本轮 GPU 小时：',S['new_gpu_stage_hours'],'累计：',S['cumulative_gpu_stage_hours'])\ndisplay(read_json(ROOT/'runs/verification.json'))\nfor name in ['aligned_original','enhanced_frozen']:\n p=ROOT/f'runs/final/{name}_candidate.csv';frame=pd.read_csv(p)\n assert frame.shape==(289,218) and frame.columns.tolist()==['timestamp',*D.columns]\n assert np.isfinite(frame.iloc[:,1:]).all().all() and (frame.iloc[:,1:]>=0).all().all()\n assert pd.DatetimeIndex(pd.to_datetime(frame.timestamp)).as_unit('ns').equals(D.timestamps[1728:2017].as_unit('ns'))\n assert sha(p)==read_json(p.with_suffix('.json'))['sha256']\n print('CSV核验通过：',p.name)"),
    m('## 复现与思考\n\n在同级保留原项目数据和环境，执行 `python predict.py --device cpu --foundation ../forecast/research_round5_20261012/extension/cell_217_round5_candidate.csv --out runs/reproduced.csv`。训练和回测方法见 README。\n\n思考：为什么单模型更弱仍能改善融合？相同轮数与相同更新数分别控制了什么？若每个区间的点估计均为正，但置信区间跨 0，应该怎样表述结论？')]
    nbf.write(nb,path);print('REPORT_AND_NOTEBOOK_WRITTEN',len(nb.cells))

if __name__=='__main__':main()
