"""Build inspectable reports from saved results; never tunes from repeated audit."""
from pathlib import Path
import json,html
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.common import ROOT,BASE,PREVIOUS,DEV,AUDIT,FINAL,METRICS,Data,read_json,write_json,sha,code_hash,REFERENCE,BUDGET
from research.model import Config
from research.train import identity
from research.data import Bank

def main():
    data=Data(); out=ROOT/'runs/main'; reports=out/'reports'; reports.mkdir(parents=True,exist_ok=True)
    frozen=read_json(out/'frozen.json'); old=read_json(PREVIOUS/'runs/main/repeated_audit.json')
    retained=(out/'retained_previous.json').exists()
    audit=old if retained else read_json(out/'repeated_audit.json')
    rows=[]
    for name,scores in [('Fusion reference',old['reference']),('Previous LSTM',old['scores']),('This iteration',audit['scores'])]:
        rows.append({'model':name,**{k:scores[k] for k in METRICS}})
    comparison=pd.DataFrame(rows)
    comparison.to_csv(reports/'repeated_historical_comparison.csv',index=False)
    changes=pd.DataFrame({'metric':METRICS,
        'previous_vs_fusion_percent':[100*(old['scores'][k]/old['reference'][k]-1) for k in METRICS],
        'current_vs_fusion_percent':[100*(audit['scores'][k]/old['reference'][k]-1) for k in METRICS],
        'current_vs_previous_percent':[100*(audit['scores'][k]/old['scores'][k]-1) for k in METRICS]})
    changes.to_csv(reports/'error_changes.csv',index=False)
    development=[]
    roots=[out]+[p.parent for p in (ROOT/'runs').glob('phase*/extended.json')]
    for directory in roots:
        if not (directory/'screening.json').exists(): continue
        extended={r['id']:r for r in read_json(directory/'extended.json')}
        for row in read_json(directory/'screening.json'):
            row=extended.get(row['id'],row)
            effort=[]
            for fold in row['folds']:
                # Folder names are portable even though stored server paths are absolute.
                loc=directory/'search'/row['id']/str(fold['origin'])
                summary=read_json(loc/'summary.json'); history=read_json(loc/'history.json')
                updates=[int(np.ceil(summary['samples']/h['batch_size'])) for h in history]
                effort.append({'all_updates':sum(updates),'chosen_updates':sum(updates[:fold['best_epoch']]),
                               'seconds':summary['training_epoch_seconds']})
            development.append({'phase':directory.name,'name':row['config']['name'],'relative_mean':row['rank_key'][0],
                'parameters':row['rank_key'][2],'epochs':','.join(str(r['best_epoch']) for r in row['folds']),
                'optimizer_updates_completed':sum(e['all_updates'] for e in effort),
                'optimizer_updates_through_chosen_epochs':sum(e['chosen_updates'] for e in effort),
                'training_epoch_seconds':sum(e['seconds'] for e in effort),
                **{k:float(np.mean([r['scores'][k] for r in row['folds']])) for k in METRICS}})
    dev=pd.DataFrame(development).sort_values('relative_mean')
    dev.to_csv(reports/'development.csv',index=False)
    candidates=read_json(out/'candidates.json')
    pd.DataFrame([{'name':c['name'],'members':len(c['members']),'relative_mean':c['rank_key'][0],'worst_fold_metric_ratio':c['rank_key'][1],
                    'parameters':c['rank_key'][2]} for c in candidates]).to_csv(reports/'seed_candidates.csv',index=False)
    seed_rows=[]; seen=set()
    from research.common import decision,reference
    for candidate in candidates:
        for member in candidate['members']:
            if member['backend']!='v4': continue
            cfg=Config(**member['config']); key=identity(cfg)
            if key in seen: continue
            seen.add(key)
            paths=list((ROOT/'runs').glob(f'*/search/{key}/*/summary.json'))+list((ROOT/'runs').glob(f'*/replicas/{key}/*/summary.json'))
            records={int(path.parent.name):read_json(path) for path in paths}
            if all(origin in records for origin in DEV):
                seed_rows.append({'name':cfg.name,'seed':cfg.seed,
                    'relative_mean':float(np.mean([decision(records[o]['scores'],reference(data,o))['relative_mean'] for o in DEV])),
                    'best_epochs':','.join(str(records[o]['best_epoch']) for o in DEV)})
    pd.DataFrame(seed_rows).to_csv(reports/'individual_seeds.csv',index=False)
    coverage=[]
    from research.protocol import matrix
    configurations={cfg.name:cfg for cfg in matrix()}
    for name in ['control288','control144','early144','control96','early96','early144_full_targets']:
        cfg=configurations[name]
        for origin in DEV:
            bank=Bank(data,origin,cfg,'cpu')
            horizons=np.minimum(289,origin-np.array(bank.origins))
            seen_labels=set(int(i) for o in bank.origins for i in range(o,min(o+289,origin)))
            coverage.append({'name':name,'origin':origin,'lookback':cfg.lookback,'early_windows':cfg.early_windows,
                             'partial_targets':cfg.partial_targets,'first_target_index':min(seen_labels),
                             'distinct_target_timestamps':len(seen_labels),'window_origins':len(bank.origins),
                             'cell_windows':bank.size,'observed_labels_with_repeats':int(horizons.sum()*217)})
    comparisons=[]
    dev_index=dev.set_index('name')
    for control,variant,question in [
        ('control288','control144','shorter input, identical starting origin'),
        ('control144','early144','earlier real labels with matched 144-step context'),
        ('control96','early96','earlier real labels with matched 96-step context'),
        ('early144','early144_sqrt_pinball','square-root versus log1p targets'),
        ('early144','early144_asinh_pinball','asinh versus log1p targets'),
        ('early144','early144_full_targets','full-only versus partial observed labels'),
        ('early144','early144_metric25','raw metric auxiliary objective'),
        ('control288','long_sqrt_pinball','square-root target with fixed 288-step context and pinball loss'),
        ('control288','long_asinh_pinball','asinh target with fixed 288-step context and pinball loss'),
        ('long_log_mse','sqrt288_mse','square-root target with fixed 288-step context and MSE'),
        ('long_log_mse','asinh288_mse','asinh target with fixed 288-step context and MSE'),
        ('control288','long_metric25','raw metric auxiliary with fixed 288-step context')]:
        if control in dev_index.index and variant in dev_index.index:
            left=float(dev_index.loc[control,'relative_mean']); right=float(dev_index.loc[variant,'relative_mean'])
            comparisons.append({'control':control,'variant':variant,'question':question,
                                'control_ratio':left,'variant_ratio':right,'change_percent':100*(right/left-1)})
    pd.DataFrame(comparisons).to_csv(reports/'matched_comparisons.csv',index=False)
    pd.DataFrame(coverage).to_csv(reports/'training_coverage.csv',index=False)
    cost=read_json(PREVIOUS/'runs/main/benchmark.json') if retained else read_json(out/'benchmark.json')
    previousreport=read_json(PREVIOUS/'runs/main/reports/result.json')
    previouscost={'foundation':{'fusion':previousreport['foundation_benchmark']},'selected':previousreport['benchmark'],'total_occupied_gpu_hours':previousreport['total_occupied_gpu_hours']}
    foundation=previouscost['foundation']['fusion']
    occupied=sum(read_json(BUDGET)['charged_seconds'].values())/3600
    current_r=float(np.mean([audit['scores'][k]/old['reference'][k] for k in METRICS]))
    prior_r=old['decision']['relative_mean']
    initial_dev=read_json(PREVIOUS/'runs/main/frozen.json')['selected']['rank_key'][0]
    report={'retained_previous':retained,'selected_name':frozen['selected']['name'],'members':frozen['members'],
            'development_relative_mean':frozen['selected']['rank_key'][0],'previous_development_relative_mean':initial_dev,
            'repeated_history_relative_mean':current_r,'previous_history_relative_mean':prior_r,
            'mean_relative_error_change_vs_previous_percent':100*(current_r/prior_r-1),
            'difference_from_fusion_percent':100*(current_r-1),
            'current':audit['scores'],'previous':old['scores'],'fusion':old['reference'],
            'benchmark':cost,'previous_benchmark':previouscost['selected'],'foundation_benchmark':foundation,
            'total_occupied_gpu_hours':occupied,
            'added_occupied_gpu_hours':occupied-previouscost['total_occupied_gpu_hours'],
            'decision_vs_fusion':audit['decision'],'history_is_exposed':True,'official_hidden_test_unknown':True,'submitted':False,
            'data':data.fingerprint,'code_sha256':code_hash()}
    telemetry=ROOT/'runs/verification/gpu_usage.csv'
    if telemetry.exists() and telemetry.stat().st_size:
        usage=pd.read_csv(telemetry,header=None,names=['timestamp','gpu_util_percent','memory_util_percent','memory_used_mib','power_w'])
        for col in usage.columns[1:]: usage[col]=pd.to_numeric(usage[col],errors='coerce')
        usage=usage.dropna()
        if len(usage):
            report['training_telemetry']={'samples':len(usage),'scope':'Representative 10-minute sample during the search; includes transitions and validation.',
                'median_gpu_util_percent':float(usage.gpu_util_percent.median()),
                'p95_gpu_util_percent':float(usage.gpu_util_percent.quantile(.95)),
                'max_memory_used_mib':float(usage.memory_used_mib.max()),
                'median_power_w':float(usage.power_w.median())}
    write_json(reports/'result.json',report)
    ax=changes.set_index('metric')[['previous_vs_fusion_percent','current_vs_fusion_percent']].plot.bar(figsize=(9,4),rot=0,
       ylabel='Error change vs fusion (%)',color=['#aaa','#1976d2'])
    ax.axhline(0,color='black',lw=.8); ax.legend(['Previous LSTM','New LSTM']); ax.set_xlabel(''); ax.set_title('Repeated historical evaluation (not an unseen test)'); ax.figure.tight_layout(); ax.figure.savefig(reports/'error_changes.png',dpi=160); plt.close(ax.figure)
    ax=dev.head(12).sort_values('relative_mean',ascending=False).plot.barh(x='name',y='relative_mean',figsize=(8,5),legend=False)
    ax.axvline(1,color='black',ls='--'); ax.axvline(initial_dev,color='orange',ls=':')
    ax.set_xlabel('Development error / fusion error'); ax.figure.tight_layout(); ax.figure.savefig(reports/'development.png',dpi=160); plt.close(ax.figure)
    if not retained:
        p=np.load(out/f'prediction_{AUDIT}.npy'); truth=data.values[AUDIT:AUDIT+289]
        from research.common import metrics
        diagnostic=[]
        models={'Fusion':np.load(REFERENCE/f'fusion_{AUDIT}.npy'),'Previous LSTM':np.load(PREVIOUS/f'runs/main/prediction_{AUDIT}.npy'),'This iteration':p}
        for name,pred in models.items():
            for label,sl in [('1-96',slice(0,96)),('97-192',slice(96,192)),('193-289',slice(192,289))]:
                diagnostic.append({'model':name,'segment':label,**metrics(truth[sl],pred[sl]),'signed_bias':float((pred[sl]-truth[sl]).mean())})
            peak=truth>=1e6
            diagnostic.append({'model':name,'segment':'peak >=1e6',**metrics(truth[peak],pred[peak]),'signed_bias':float((pred[peak]-truth[peak]).mean())})
        pd.DataFrame(diagnostic).to_csv(reports/'segments.csv',index=False)
        cell_rows=[]
        for name,pred in models.items():
            for i,cell in enumerate(data.columns):
                cell_rows.append({'model':name,'cell':cell,**metrics(truth[:,i],pred[:,i]),
                                  'signed_bias':float((pred[:,i]-truth[:,i]).mean())})
        pd.DataFrame(cell_rows).to_csv(reports/'per_cell.csv',index=False)
        # Choose representative cells using observed training scale, not audit errors.
        order=np.argsort(data.values[:AUDIT].mean(0))
        selected_cells=[int(order[-1]),int(order[len(order)//2]),int(order[0])]
        fig,axes=plt.subplots(2,2,figsize=(12,6),sharex=True)
        x=np.arange(1,290)
        for ax,cell in zip(axes.flat,[None,*selected_cells]):
            series=truth.mean(1) if cell is None else truth[:,cell]
            ax.plot(x,series,color='black',lw=1.3,label='Observed')
            for name,color in [('Fusion','#8c6bb1'),('This iteration','#1976d2')]:
                pred=models[name].mean(1) if cell is None else models[name][:,cell]
                ax.plot(x,pred,lw=1,label=name,color=color)
            ax.set_title('Network mean' if cell is None else data.columns[cell])
            ax.set_xlabel('Forecast step'); ax.set_ylabel('Flow'); ax.legend(fontsize=8)
        fig.suptitle('Repeated historical forecasts; cells chosen by training-period scale')
        fig.tight_layout(); fig.savefig(reports/'forecast_examples.png',dpi=160); plt.close(fig)
        first=frozen['members'][0]; config=Config(**first['config'])
        histories=list((ROOT/'runs').glob(f'*/search/{identity(config)}/*/history.json'))
        fig,axes=plt.subplots(1,2,figsize=(10,3.5))
        for path in histories:
            h=pd.DataFrame(read_json(path))
            axes[0].plot(h.epoch,h.train_loss,label=path.parent.name)
            axes[1].plot(h.epoch,h.selection_ratio,label=path.parent.name)
        axes[0].set_title('Selected structure training loss'); axes[1].set_title('Development selection ratio')
        for ax in axes: ax.set_xlabel('epoch'); ax.legend()
        fig.tight_layout(); fig.savefig(reports/'learning_curves.png',dpi=160); plt.close(fig)
        single=np.load(out/'final_models'/str(FINAL)/'0/prediction.npy')
        frame=pd.DataFrame(single,columns=data.columns); frame.insert(0,'timestamp',data.timestamps[FINAL:FINAL+289])
        frame.to_csv(out/'candidate_seed42.csv',index=False)
        write_json(out/'single_candidate_manifest.json',{'sha256':sha(out/'candidate_seed42.csv'),'role':'fixed first member, not selected by repeated history','submitted':False})
    if not retained:
        from research.common import metrics
        fixed_rows=[]
        subset_preds=[np.load(out/'final_models'/str(AUDIT)/str(i)/'prediction.npy') for i in range(len(frozen['members']))]
        for count in sorted(set([1,min(3,len(subset_preds)),len(subset_preds)])):
            pred=np.mean(subset_preds[:count],axis=0); score=metrics(data.values[AUDIT:AUDIT+289],pred)
            fixed_rows.append({'members':count,'role':'frozen primary' if count==len(subset_preds) else 'fixed member/subset diagnostic; not reselected',
                               **{k:score[k] for k in METRICS},**decision(score,old['reference'])})
        pd.DataFrame(fixed_rows).to_csv(reports/'fixed_member_comparison.csv',index=False)
        if (out/'member_benchmarks.json').exists():
            write_json(reports/'member_costs.json',read_json(out/'member_benchmarks.json'))
    body='<h1>LSTM 第四轮优化结果</h1><p>本轮是在历史检验已公开后进行的探索性优化。只用开发折选型，以下历史结果为重复回测，不能解释为新的盲测。</p>'
    body+=f'<p>开发折相对误差均值：{initial_dev:.4f} → {frozen["selected"]["rank_key"][0]:.4f}。重复历史回测：{prior_r:.4f} → {current_r:.4f}。内部相对均值不是官方综合分。</p>'
    body+='<h2>与原融合方案及上一版 LSTM 比较</h2>'+comparison.to_html(index=False,float_format=lambda x:f'{x:,.4f}')
    body+=changes.to_html(index=False,float_format=lambda x:f'{x:.2f}')+'<img src="error_changes.png">'
    if not retained:
        body+='<h2>固定成员与三种子诊断</h2>'+pd.DataFrame(fixed_rows).to_html(index=False,float_format=lambda x:f'{x:.4f}')
        body+='<p>仅作固定成员/子集报告，不用这些重复历史分数重新选择主候选。主候选的成员及配置在文末固定记录中列出。</p>'
    body+='<h2>开发折与选择</h2><img src="development.png">'+dev.to_html(index=False,float_format=lambda x:f'{x:.4f}')
    body+='<h2>配对机制比较</h2>'+pd.DataFrame(comparisons).to_html(index=False,float_format=lambda x:f'{x:.4f}')
    body+='<h2>训练样本利用</h2>'+pd.DataFrame(coverage).to_html(index=False)+'<p>窗口高度重叠，样本条数不代表同等数量的独立观测。新增窗口也改变每轮更新次数；配对结果反映这些因素的联合影响，不是孤立的数据量因果效应。</p>'
    body+=f'<h2>成本</h2><p>本轮新增占用 {report["added_occupied_gpu_hours"]:.3f} GPU 小时，累计 {occupied:.3f} 小时。最终完整预测中位数 {cost["median_seconds"]:.4f} 秒，融合参考 {foundation["median_seconds"]:.4f} 秒。预训练的历史成本未知。</p>'
    body+='<h2>固定配置</h2><pre>'+html.escape(json.dumps(frozen['members'],ensure_ascii=False,indent=2))+'</pre>'
    if not retained: body+='<img src="learning_curves.png"><img src="forecast_examples.png">'
    body+='<p>保留旧候选；未自动提交比赛。真正泛化结论仍需官方隐藏测试集验证。</p>'
    (reports/'report.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;max-width:1200px;margin:36px auto;padding:0 16px;color:#172033}table{border-collapse:collapse;font-size:13px}td,th{padding:8px;border:1px solid #ddd}img{max-width:100%}pre{background:#f3f5f8;padding:16px}</style>'+body,encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))
if __name__=='__main__': main()
