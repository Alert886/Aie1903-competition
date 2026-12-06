"""All registered candidate/control outcomes; never add candidates after scoring."""
import csv,json
import flatness as f


def main():
    f.validate();rows=f.a.read_json(f.ROOT/'runs/all_dev_results.json');frozen=f.a.read_json(f.ROOT/'runs/frozen.json')
    eligible_rows=[r for r in rows if not r['diagnostic_only']]
    def compact(r):return {k:r[k] for k in ['id','config','steps','readout','comparisons']}
    best=min(eligible_rows,key=lambda r:r['comparisons']['bestpure']['mean_ratio'])
    failures=[]
    for r in eligible_rows:
        x=r['comparisons']['bestpure'];why=[]
        if x['mean_ratio']>=1-f.EPS:why.append('mean_not_better')
        if x['improved_metrics']<4:why.append('fewer_than_four_mean_metrics')
        if x['winning_windows']<2:why.append('fewer_than_two_winning_windows')
        if max(max(v) for v in x['ratios'])>1.02+f.EPS:why.append('fold_metric_regression_above_two_percent')
        failures.append({'id':r['id'],'failed_gates':why})
    diagnostics={}
    for head in ['normal','mq']:
        h=[r for r in eligible_rows if r['config']['head']==head]
        diagnostics[head]={'best_sam_vs_same_updates':compact(min([r for r in h if r['config']['optimizer_kind'].startswith('sam')],key=lambda r:r['comparisons']['matched_same_updates']['mean_ratio'])),
            'best_average_vs_own_raw':compact(min([r for r in h if r['readout']!='raw'],key=lambda r:r['comparisons']['same_trajectory_raw']['mean_ratio']))}
    report={'sources':f.stamp(),'summary_code_sha256':f.a.sha(__file__),'candidate_count':len(eligible_rows),
        'diagnostic_count':len(rows)-len(eligible_rows),'frozen_ids':[r['id'] for r in frozen['candidates']],
        'best_overall_diagnostic':compact(best),'head_diagnostics':diagnostics,'failures':failures,
        'development_only':True,'confirmation_evaluated':False,
        'warning':'Positive matched-control gains are not automatically gains over bestpure; diagnostics never enter selection'}
    f.a.write_json(f.ROOT/'runs/summary.json',report)
    with (f.ROOT/'runs/all_comparisons.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        columns=['id','diagnostic_only','reference','mean_gain_percent','improved_metrics','winning_windows','worst_metric_regression_percent','MAE','RMSE','MAPE','M3','M6']
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for r in rows:
            for reference,x in r['comparisons'].items():writer.writerow(dict(id=r['id'],diagnostic_only=r['diagnostic_only'],reference=reference,
                **{k:x[k] for k in columns[3:7]},**x['mean_metric_gain_percent']))
    print(json.dumps({'best':best['id'],'gain_vs_bestpure':best['comparisons']['bestpure']['mean_gain_percent'],'frozen':report['frozen_ids']}))


if __name__=='__main__':main()
