from pathlib import Path
import argparse,json,html
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat as nbf
from blend import ROOT,Data,METRICS,read_json,write_json,sha,decision

def report(out,notebook):
    summary=read_json(out/'summary.json'); f=read_json(out/'frozen.json'); protocol=read_json(out/'protocol.json')
    assert sha(ROOT/'blend.py')==protocol['code_sha256']
    for path,h in protocol['input_hashes'].items(): assert sha(path)==h,path
    assert sha(out/'protocol.json')==f['protocol_sha256'] and sha(out/'development.json')==f['development_sha256']
    scores=pd.read_csv(out/'historical_comparison.csv'); dev=pd.read_csv(out/'development.csv')
    fold_rows=[]
    for fold in f['selected']['folds']:
        decision_row=decision(fold['scores'],fold['reference'])
        fold_rows.append({'origin':fold['origin'],'mean_gain_percent':100*(1-decision_row['relative_mean']),
                          'wins':decision_row['wins'],'passes_strict_fold_gate':decision_row['passes'],
                          **{k+'_gain_percent':100*(1-fold['ratios'][k]) for k in METRICS}})
    folds=pd.DataFrame(fold_rows); folds.to_csv(out/'development_fold_checks.csv',index=False)
    all_folds_pass=bool(folds.passes_strict_fold_gate.all())
    consistency=('三个开发折均通过逐折标准；它们重叠，仍不能据此证明隐藏测试会改善。' if all_folds_pass else '至少一个开发折未通过逐折均衡标准，因此仅保存实验候选，不宣称稳定提升。')
    baseline=scores.set_index('model').loc['latest_lora_smooth']
    hybrid=scores.set_index('model').loc['latest_plus_lstm']
    comparison=pd.DataFrame({'metric':METRICS,'latest_foundation':[baseline[k] for k in METRICS],
        'plus_lstm':[hybrid[k] for k in METRICS],'relative_improvement_percent':[100*(1-hybrid[k]/baseline[k]) for k in METRICS]})
    comparison.to_csv(out/'latest_comparison.csv',index=False)
    conclusion={'improves_development_average':summary['improved_development'],
        'all_development_folds_pass':bool(folds.passes_strict_fold_gate.all()),
        'mean_gain_against_latest_repeated_history_percent':float(hybrid['gain_vs_latest_percent']),
        'history_is_exposed':True,'recommendation':'Experimental candidate only; no automatic replacement. '+('All development folds pass, but overlap and hidden-test uncertainty remain.' if all_folds_pass else 'Improvement is not consistent across all development folds.'),
        'latest_recipe_weight_selected_on_original_baseline_only':True,'submitted':False}
    diversity_path=ROOT.parent/'lstm_round4/runs/hybrid_diversity/next_step.json'
    diversity=read_json(diversity_path) if diversity_path.exists() else None
    if diversity is not None:
        conclusion['additional_development_only_screen']=diversity
    write_json(out/'conclusion.json',conclusion)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for mode,group in dev.groupby('mode'):
        group=group.sort_values('lstm_weight'); axes[0].plot(group.lstm_weight*100,100*(1-group.relative_mean),marker='o',label=mode)
    axes[0].axhline(0,color='black',lw=.8); axes[0].axvline(summary['lstm_weight']*100,color='grey',ls=':')
    axes[0].set_xlabel('LSTM weight (%)'); axes[0].set_ylabel('Development mean error reduction (%)'); axes[0].legend(fontsize=8)
    axes[0].set_title('Development average alone does not enforce balance')
    axes[1].bar(comparison.metric,comparison.relative_improvement_percent,color=['#d95f02' if v<0 else '#1b9e77' for v in comparison.relative_improvement_percent])
    axes[1].axhline(0,color='black',lw=.8); axes[1].set_ylabel('Error reduction vs LoRA + smooth (%)')
    axes[1].set_title('Repeated historical evaluation; larger is better')
    fig.tight_layout();fig.savefig(out/'tradeoffs.png',dpi=160);plt.close(fig)
    body='<h1>原融合方案 + 从零 LSTM：互补性实验</h1>'
    body+=f'<p>选择 {100*(1-summary["lstm_weight"]):g}% 原融合 + {100*summary["lstm_weight"]:g}% LSTM，使用 {html.escape(summary["selected_mode"])} 均值。权重仅在 720、864、1008 开发折选择；冻结后用于 1439 重复历史回测。新版 LoRA + 平滑修正直接沿用同一权重。</p>'
    body+='<p><strong>'+consistency+'</strong></p>'
    body+='<h2>对引用任务中新方案的进一步收益</h2>'+comparison.to_html(index=False,float_format=lambda v:f'{v:,.5f}')
    body+='<img src="tradeoffs.png"><h2>各开发折一致性</h2>'+folds.to_html(index=False,float_format=lambda v:f'{v:.4f}')
    body+='<h2>同窗口全部方案</h2>'+scores.to_html(index=False,float_format=lambda v:f'{v:.5f}')
    body+='<h2>开发权重搜索</h2>'+dev.to_html(index=False,float_format=lambda v:f'{v:.6f}')
    if diversity is not None:
        body+='<h2>补充互补性筛选</h2><p>另比较原六成员 LSTM，以及 log-MSE、sqrt-pinball、asinh-pinball 三条训练分支，共 56 种混合。没有一种在三个开发折均满足平均改善、至少三项改善、单项退步不超过 2% 的标准。因此按登记规则停止这条分支，没有继续用重复历史区间挑选结果。</p>'
    body+='<p>内部平均误差比值不是官方综合分。历史区间已经曝光；官方隐藏测试表现未知。旧 CSV 使用不同的日历日校准，不能将本表误称为两份正式提交之间的收益。LSTM 权重完全保持原样，融合只组合预测，不把外部模型预测用于 LSTM 训练。</p>'
    (out/'report.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;max-width:1250px;margin:30px auto;padding:0 16px}table{border-collapse:collapse;font-size:12px}td,th{padding:7px;border:1px solid #ddd}img{max-width:100%}</style>'+body,encoding='utf-8')
    m=nbf.v4.new_markdown_cell;c=nbf.v4.new_code_cell
    nb=nbf.read(notebook,as_version=4) if notebook.exists() else nbf.v4.new_notebook()
    relative=out.relative_to(ROOT).as_posix()
    nb.cells=[
    m('# 原融合方案与从零 LSTM 的互补性验证\n\n这是预测层融合。LSTM 的训练权重、数据和训练目标不变，没有使用预训练模型当教师。所有历史结果均已曝光，只能报告为探索性回测。'),
    c("from pathlib import Path\nimport json,sys\nimport numpy as np\nimport pandas as pd\nfrom IPython.display import display,Image\nROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'blend.py').exists())\nsys.path.insert(0,str(ROOT))\nfrom blend import Data,blend,rank,sha,read_json\nOUT=ROOT/"+repr(relative)+"\nsummary=read_json(OUT/'summary.json')\nfrozen=read_json(OUT/'frozen.json')\nprint('LSTM 权重：',summary['lstm_weight'],'融合方式：',summary['selected_mode'])"),
    m('## 结果先行\n\n'+consistency+'下面与引用任务里的 LoRA + 平滑时刻修正方案在完全相同的 1439 起点比较。相对改善为正表示误差下降，负表示退步。'),
    c("display(pd.read_csv(OUT/'latest_comparison.csv').round(5))\ndisplay(pd.read_csv(OUT/'development_fold_checks.csv').round(5))\ndisplay(read_json(OUT/'conclusion.json'))\ndisplay(Image(filename=str(OUT/'tradeoffs.png')))"),
    m('## 较弱模型为什么可能有帮助\n\n设原方案误差为 e_F，LSTM 误差为 e_L。线性融合误差是 `(1-a)e_F + a e_L`。其均方误差包括交叉项 `2a(1-a)E[e_F e_L]`；只要两者并非总朝同一方向出错，少量混合就可能降低误差。这个结论不保证 MAPE 等其他指标同步改善。\n\n例：真实值 100，原方案预测 120，LSTM 预测 70。各自绝对误差 20 和 30，但 80%/20% 混合预测 110，误差只有 10。'),
    c("truth=100; original=120; lstm=70\ncombined=.8*original+.2*lstm\nprint('示例混合预测：',combined,'绝对误差：',abs(combined-truth))\ndisplay(summary['error_complementarity'])"),
    m('## 少量全局权重，避免过度拟合\n\n登记 LSTM 权重 0、5%、10%、20%、35%、50%、75%、100%，比较算术均值和 log1p 空间的几何均值。只用三个开发折选择权重。要求平均误差下降、平均指标至少三项改善，且任一开发折单项退步不超过 2%；没有合格混合时沿用原方案。\n\n平均误差最低的权重不一定符合多指标均衡要求。下表保留全部尝试；另逐折检查一致性，避免把总体平均改善误称为跨折稳定胜出。'),
    c("display(pd.read_csv(OUT/'development.csv'))\nfor fold in frozen['selected']['folds']:\n    print(fold['origin'],{k:round(100*(1-v),4) for k,v in fold['ratios'].items()})"),
    m('## 原方案与引用任务的新方案\n\n先在原对齐基线上选择混合权重，然后直接将同一权重用于已冻结的 LoRA + 平滑修正预测，没有根据该方案的历史结果重新调权重。两个项目在 1439 和 1728 起点的原基线预测已逐元素核对一致。LoRA 新方案缺少这里全部开发折的预测，因此这个迁移检验不能替代一套完整开发验证。'),
    c("display(pd.read_csv(OUT/'historical_comparison.csv').round(5))\ndisplay(read_json(OUT/'verification.json'))\nfor origin in [1439,1728]: display(read_json(OUT/f'enhanced_provenance_{origin}.json'))"),
    m('## 候选与复现\n\n运行 `python blend.py --lstm-project ../'+Path(protocol['lstm_project']).name+' --out runs/new_experiment`。权重选择完成后先写冻结文件，再算重复历史结果。旧候选保持不变；没有自动提交。候选增加很小的 CPU 混合成本，但实际推理仍需运行原模型和 LSTM，不能把读取缓存的速度当作整套模型速度。'),
    c("data=Data()\nfor name in ['original_plus_lstm','latest_plus_lstm']:\n    p=OUT/f'{name}_candidate.csv'; frame=pd.read_csv(p)\n    assert frame.shape==(289,218) and frame.columns.tolist()==['timestamp',*data.columns]\n    assert np.isfinite(frame.iloc[:,1:].to_numpy()).all() and (frame.iloc[:,1:]>=0).all().all()\n    assert pd.DatetimeIndex(pd.to_datetime(frame.timestamp)).as_unit('ns').equals(data.timestamps[1728:2017].as_unit('ns'))\n    assert sha(p)==read_json(OUT/f'{name}_candidate_manifest.json')['sha256']\n    print('验证通过：',p.name)\nprint('官方隐藏测试分数未知，未提交。')")]
    if diversity is not None:
        nb.cells.extend([
            m('## 补充 56 种混合为什么没有继续\n\n新增 log-MSE、sqrt-pinball、asinh-pinball 三条从零训练分支，与原六成员 LSTM 一起比较四个预测源。每源 14 种混合，共 56 种。进一步要求每个开发折都平均改善、至少三项改善，且单项退步不超过 2%。\n\n没有组合通过这一逐折标准；部分平均值更好，但一致性不足。按登记规则没有为这些结果追加种子或计算重复历史分数，避免反复挑选有利的回测。'),
            c("diversity=ROOT.parent/'lstm_round4/runs/hybrid_diversity'\ndisplay(read_json(diversity/'next_step.json'))\nrows=pd.read_csv(diversity/'screening.csv')\nprint('登记混合数量：',len(rows))\ndisplay(rows.head(10))")])
    nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'}
    nbf.write(nb,notebook)
    print(json.dumps(conclusion,ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'runs/v3');p.add_argument('--notebook',type=Path,default=ROOT/'output/jupyter-notebook/hybrid-results.ipynb')
    a=p.parse_args();report(a.out.resolve(),a.notebook.resolve())
