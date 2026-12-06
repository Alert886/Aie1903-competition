"""Fixed quantile15 sensitivity after the user's majority-fold/mean criterion update."""
import csv, time
import numpy as np
import diverse_run as run
b=run.b;ROOT=run.ROOT


def main():
    output=ROOT/'runs/quantile15_seed_sensitivity.json'
    assert not output.exists(), 'Sensitivity audit is append-only; do not overwrite.'
    frozen=b.read(ROOT/'runs/frozen.json')
    assert frozen['source_sha256']==b.sha(ROOT/'diverse_run.py')
    assert frozen['protocol_sha256']==b.sha(ROOT/'protocol.json')
    recipe=next(r for r in frozen['selected'] if r['name']=='log_quantile40_l15_n150_joint5')
    rows=[];hashes={};all_ps={};table=[]
    for seed in [42,1903,2026]:
        predictions={};hashes[str(seed)]={}
        for o in b.ALL+[1728]:
            source=b.NEXT/f'runs/neural/{b.NEURAL}/seed{seed}/{o}/prediction0600.npy'
            hashes[str(seed)][str(o)]=b.sha(source);neural=np.load(source)
            base,d,names,count=run.design(recipe['branch'],recipe['structure'],o)
            assert names[5:10]==[f'neural_load{i}' for i in range(5)]
            delta=np.expm1(np.log1p(base)+np.clip(np.log1p(neural)-np.log1p(base),-np.log(1.5),np.log(1.5)))-base
            d[...,5:10]=delta[...,None]*b.hats(base)
            p=np.maximum(base+d@np.array(recipe['coefficients']),0);predictions[o]=p
            dest=ROOT/f'runs/quantile15_sensitivity/{seed}/{o}.npy';dest.parent.mkdir(parents=True,exist_ok=True);np.save(dest,p)
            if seed==42:assert np.array_equal(p,run.predict(recipe,o))
        report=b.report(predictions,b.ALL);rows.append({'seed':seed,**report});all_ps[seed]=predictions
    average={o:np.mean([all_ps[s][o] for s in [42,1903,2026]],axis=0) for o in b.ALL+[1728]}
    for o,p in average.items():
        dest=ROOT/f'runs/quantile15_sensitivity/equal_average/{o}.npy';dest.parent.mkdir(parents=True,exist_ok=True);np.save(dest,p)
    rows.append({'seed':'equal_average_diagnostic_only',**b.report(average,b.ALL)})
    data=b.Data()
    for row in rows:
        for ref in ['baseline','tradeoff']:
            gains=[f[ref]['mean_gain_percent'] for f in row['folds']]
            row[ref]['improved_mean_origins']=sum(g>0 for g in gains)
            row[ref]['worst_fold_mean_gain_percent']=min(gains)
            row[ref]['all_five_mean_improve']=all(g>0 for g in row[ref]['metric_gain_percent'].values())
            row[ref]['majority_and_mean_improve']=sum(g>0 for g in gains)>len(gains)/2 and row[ref]['mean_gain_percent']>0
        for fold in row['folds']:
            for ref in ['baseline','tradeoff']:
                r={'seed':row['seed'],'origin':fold['origin'],'timestamp':str(data.timestamps[fold['origin']]),'reference':ref,
                   'improved_metric_count':fold[ref]['wins'],'mean_gain_percent':fold[ref]['mean_gain_percent']}
                r.update(dict(zip(b.METRICS,100*(1-np.array(fold[ref]['ratios'])))));table.append(r)
        print(row['seed'],{ref:{k:row[ref][k] for k in ['mean_gain_percent','weakest_gain_percent','improved_mean_origins','all_five_mean_improve','worst_fold_mean_gain_percent']} for ref in ['baseline','tradeoff']},flush=True)
    with (ROOT/'runs/quantile15_metric_gains.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    result={'recipe':recipe['name'],'frozen_seed':42,'created_unix':time.time(),
        'reason':'User now permits some historical intervals to worsen if a majority improve and the average decreases. This checks an already frozen candidate without any new fitting.',
        'method':'Frozen quantile15 tree and all coefficients remain unchanged; existing LSTM seeds and arithmetic prediction average are diagnostics, not a new seed/weight selection.',
        'source_sha256':b.sha(__file__),'frozen_sha256':b.sha(ROOT/'runs/frozen.json'),'input_sha256':hashes,
        'gpu_hours':0,'training_runs':0,'historical_windows_previously_exposed':True,'independent_holdout':False,'results':rows}
    b.write(output,result)
    lines=['# 冻结 quantile15 的种子与区间敏感性','',
        '用户将条件放宽为多数区间改善、平均误差下降后，对已冻结 `log_quantile40_l15_n150_joint5` 重新整理结果，并固定树和系数替换三个已存在的 LSTM 种子。没有新搜索、训练、重调系数或按结果改选种子。seed42 仍是原冻结配方。历史窗口重复曝光，不是新盲测。','',
        '| LSTM 种子 | 原强基准平均改善 | 上轮候选平均改善 | 原基准改善区间数 | 原基准最差单项改善 | 五项六折均值均改善 |',
        '|---|---:|---:|---:|---:|---|']
    for r in rows:
        lines.append(f'| {r["seed"]} | {r["baseline"]["mean_gain_percent"]:.6f}% | {r["tradeoff"]["mean_gain_percent"]:.6f}% | {r["baseline"]["improved_mean_origins"]}/6 | {r["baseline"]["weakest_gain_percent"]:.6f}% | {r["baseline"]["all_five_mean_improve"]} |')
    first=rows[0]
    lines+=['','## 原冻结 seed42 的五项均值','','| 指标 | 相对原强基准改善 | 相对上轮候选改善 |','|---|---:|---:|']
    for metric in b.METRICS:lines.append(f'| {metric} | {first["baseline"]["metric_gain_percent"][metric]:.6f}% | {first["tradeoff"]["metric_gain_percent"][metric]:.6f}% |')
    lines+=['','## 原冻结 seed42 的逐区间结果','','| 起点 | 原基准平均改善 | 原基准改善指标数 | 上轮候选平均改善 | 上轮候选改善指标数 |','|---|---:|---:|---:|---:|']
    for fold in first['folds']:lines.append(f'| {fold["origin"]} | {fold["baseline"]["mean_gain_percent"]:.6f}% | {fold["baseline"]["wins"]}/5 | {fold["tradeoff"]["mean_gain_percent"]:.6f}% | {fold["tradeoff"]["wins"]}/5 |')
    lines+=['','上述平均改善是五项相对误差比值平均下降，不是官方综合分；负的最差单项改善表示退步。每折五项全部改善与五项六折均值全部改善是不同标准，本候选不满足此前的每折至少四项约束。','',
        '完整 JSON：`runs/quantile15_seed_sensitivity.json`；双基准逐种子逐折 CSV：`runs/quantile15_metric_gains.csv`；全部预测：`runs/quantile15_sensitivity/`。等权结果仅是敏感性诊断；此前冻结配方未替换。','',
        '首次运行命令 `python quantile15_audit.py`。JSON 拒绝覆盖；文件 SHA256 记录在 `quantile15_manifest.json`。']
    report_path=ROOT/'QUANTILE15_AUDIT.md';report_path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    manifest_files=[Path for Path in [ROOT/'quantile15_audit.py',output,ROOT/'runs/quantile15_metric_gains.csv',report_path]]
    manifest_files.extend(sorted((ROOT/'runs/quantile15_sensitivity').rglob('*.npy')))
    b.write(ROOT/'quantile15_manifest.json',{str(p.relative_to(ROOT)):b.sha(p) for p in manifest_files})


if __name__=='__main__':main()
