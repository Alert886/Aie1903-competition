from pathlib import Path
import html
import json
import numpy as np
import pandas as pd
from .common import BASE,REFERENCE,BUDGET,DEV,AUDIT,FINAL,METRICS,metrics,seasonal,decision,read_json,write_json

def build(data,out):
    out=Path(out); reports=out/'reports'; reports.mkdir(parents=True,exist_ok=True)
    audit=read_json(out/'audit.json'); frozen=read_json(out/'frozen.json')
    rows=[]
    for backend,root in [('v1',BASE/'runs/main'),('v2',out)]:
        screened=read_json(root/'screening.json'); extended={r['id']:r for r in read_json(root/'extended.json')}
        for row in screened:
            current=extended.get(row['id'],row)
            average={k:float(np.mean([r['scores'][k] for r in current['folds']])) for k in METRICS}
            rows.append({'backend':backend,'id':row['id'],'name':row['config'].get('name',row['config'].get('model')),
                         'kind':row['config'].get('kind',row['config'].get('model')),'parameters':current['rank_key'][2],
                         'relative_mean':current['rank_key'][0],**average,'config':json.dumps(row['config'])})
    dev=pd.DataFrame(rows).sort_values('relative_mean'); dev.to_csv(reports/'development_comparison.csv',index=False)
    c=np.load(REFERENCE/f'chronos_{AUDIT}.npy'); t=np.load(REFERENCE/f'timesfm_{AUDIT}.npy')
    predictions={'Seasonal naive':seasonal(data.values,AUDIT,'naive'),
                 'Same-clock geometric mean':seasonal(data.values,AUDIT),
                 'Chronos-2':c,'TimesFM-3':t,'Equal fusion before correction':(c+t)/2,
                 'Fusion with clock correction':np.load(REFERENCE/f'fusion_{AUDIT}.npy'),
                 'Frozen scratch recurrent model':np.load(out/f'frozen_prediction_{AUDIT}.npy')}
    truth=data.values[AUDIT:AUDIT+289]; finalrows=[]; cells=[]; segments=[]
    for name,p in predictions.items():
        score=metrics(truth,p)
        finalrows.append({'model':name,**{k:score[k] for k in METRICS},**decision(score,audit['reference'])})
        if name in ['Fusion with clock correction','Frozen scratch recurrent model']:
            for j,cell in enumerate(data.columns): cells.append({'model':name,'cell':cell,**metrics(truth[:,j],p[:,j])})
            for label,sl in [('1-96',slice(0,96)),('97-192',slice(96,192)),('193-289',slice(192,289))]:
                segments.append({'model':name,'segment':label,**metrics(truth[sl],p[sl])})
            peak=truth>=1e6
            segments.append({'model':name,'segment':'peaks >= 1e6',**metrics(truth[peak],p[peak])})
    finalframe=pd.DataFrame(finalrows); finalframe.to_csv(reports/'audit_comparison.csv',index=False)
    pd.DataFrame(cells).to_csv(reports/'per_cell.csv',index=False)
    pd.DataFrame(segments).to_csv(reports/'horizon_and_peaks.csv',index=False)
    candidates=read_json(out/'candidates.json'); seeds=[]
    for i,row in enumerate(candidates):
        for rep in row['replicas']:
            seeds.append({'candidate':i+1,'backend':row['backend'],'mode':row['mode'],
                          'name':rep['config'].get('name',rep['config'].get('model')),'seed':rep['config']['seed'],
                          'relative_mean':rep['rank_key'][0],'candidate_relative_mean':row['rank_key'][0]})
    pd.DataFrame(seeds).to_csv(reports/'seed_comparison.csv',index=False)
    ab=read_json(out/'ablations.json')
    abrows=[{'removed':'none','relative_mean':ab['reference']['rank_key'][0],'change_percent':0.}]
    abrows += [{'removed':r['removed'],'relative_mean':r['rank_key'][0],
                'change_percent':100*(r['rank_key'][0]/ab['reference']['rank_key'][0]-1)} for r in ab['ablations']]
    pd.DataFrame(abrows).to_csv(reports/'confirmed_ablations.csv',index=False)
    fits=[read_json(p) for p in (out/'final_models'/str(FINAL)).glob('*/summary.json')]
    costs={'selected_final_training_seconds':sum(s['session_seconds'] for s in fits),
           'selected_training_peak_bytes':max(s['peak_allocated_bytes'] for s in fits),
           'total_occupied_gpu_hours':sum(read_json(BUDGET)['charged_seconds'].values())/3600,
           'selected':read_json(out/'benchmark.json'),'foundation':read_json(REFERENCE/'benchmark.json'),
           'pretraining_cost':'unknown','cold_excludes_python_startup':True}
    solo=BASE/'runs/main/reports/solo_benchmark.json'
    if solo.exists(): costs['foundation_solo']=read_json(solo)
    write_json(reports/'costs.json',costs)
    status={'complete':True,'selected_backend':frozen['selected']['backend'],'selected_config':frozen['selected']['config'],
            'selected_mode':frozen['selected']['mode'],'audit':audit,'costs':costs,
            'limitations':['Development windows overlap; means are not independent statistical evidence.',
                          'Entire historical data were previously viewed in the old project.',
                          'Only six observed days; large parameter count is not evidence of better generalization.',
                          'Architecture mechanisms are adaptations, not exact reproductions or original algorithm claims.',
                          'Official hidden-test accuracy remains unknown.'],
            'old_candidate_unchanged':True,'submitted':False}
    write_json(reports/'status.json',status)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    comparison=pd.DataFrame([audit['reference'],audit['scores']],index=['Fusion','Scratch recurrent'])[METRICS]
    ax=comparison.div(comparison.iloc[0]).T.plot.bar(rot=0,figsize=(9,3),ylabel='Error / fusion error')
    ax.axhline(1,color='gray',ls='--'); ax.figure.tight_layout(); ax.figure.savefig(reports/'audit_ratios.png',dpi=180); plt.close(ax.figure)
    ax=dev.plot.scatter(x='parameters',y='relative_mean',logx=True,figsize=(7,4),title='Development error and model size')
    ax.axhline(1,color='gray',ls='--'); ax.figure.tight_layout(); ax.figure.savefig(reports/'capacity_vs_error.png',dpi=180); plt.close(ax.figure)
    result='满足预先登记的整体胜出条件' if audit['decision']['passes'] else '未满足预先登记的整体胜出条件'
    body=f'<h1>从零训练循环模型：实验结果</h1><p>{result}。历史检验相对误差均值 {audit["decision"]["relative_mean"]:.4f}，五项中 {audit["decision"]["wins"]} 项改善。内部相对分数不是官方综合分。</p>'
    body+='<h2>冻结方案</h2><pre>'+html.escape(json.dumps({'backend':frozen['selected']['backend'],'mode':frozen['selected']['mode'],'members':frozen['members']},ensure_ascii=False,indent=2))+'</pre>'
    body+='<h2>最终历史检验</h2>'+finalframe.to_html(index=False,float_format=lambda x:f'{x:.4f}')
    body+='<img src="audit_ratios.png"><h2>容量与开发折表现</h2><img src="capacity_vs_error.png">'+dev.drop(columns=['config']).head(20).to_html(index=False,float_format=lambda x:f'{x:.4f}')
    body+='<h2>模块消融</h2>'+pd.DataFrame(abrows).to_html(index=False)+'<h2>计算成本</h2>'
    body+=f'<p>选定模型全量重训 {costs["selected_final_training_seconds"]:.2f} 秒；累计 GPU 阶段占用 {costs["total_occupied_gpu_hours"]:.3f} 小时。预训练模型历史训练成本未知。</p>'
    body+='<h2>解读边界</h2><ul>'+''.join('<li>'+html.escape(x)+'</li>' for x in status['limitations'])+'</ul>'
    body+='<h2>论文与代码来源</h2><ul>'+''.join(f'<li>{html.escape(s["paper"])}：<a href="{s["url"]}">论文/文档</a>；{html.escape(s["use"])}</li>' for s in read_json(out/'protocol.json')['sources'])+'</ul>'
    (reports/'report.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;max-width:1200px;margin:40px auto;color:#172033}table{border-collapse:collapse;font-size:13px}td,th{padding:8px;border:1px solid #ddd}pre{background:#f3f5f8;padding:16px}img{max-width:100%}</style>'+body,encoding='utf-8')
    return status
