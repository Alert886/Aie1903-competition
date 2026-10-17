"""Summarize all predeclared candidates, including failures, without selection changes."""
import csv,json
import mixup as m

a=m.a


def main():
    m.validate();rows=a.read_json(m.ROOT/'runs/all_dev_results.json');frozen=a.read_json(m.ROOT/'runs/frozen.json')
    diagnostic=sorted(rows,key=lambda r:r['comparisons']['bestpure']['mean_ratio'])
    best=diagnostic[0];aug=[r for r in rows if r['config']['recipe']!='none']
    def compact(row):return {k:row[k] for k in ['id','config','steps','comparisons']}
    failures=[]
    for row in rows:
        x=row['comparisons']['bestpure'];why=[]
        if x['mean_ratio']>=1-1e-8:why.append('mean_not_better_than_bestpure')
        if x['improved_metrics']<4:why.append('fewer_than_four_mean_metrics_improved')
        if x['winning_windows']<2:why.append('fewer_than_two_development_windows_improved')
        if max(max(r) for r in x['ratios'])>1.02+1e-8:why.append('fold_metric_regression_exceeds_two_percent')
        failures.append({'id':row['id'],'failed_gates':why})
    report={'sources':m.stamp(),'summary_code_sha256':a.sha(__file__),'development_only':True,
        'candidate_count':len(rows),'frozen_ids':[r['id'] for r in frozen['candidates']],
        'best_overall_by_mean_diagnostic_only':compact(best),
        'best_augmented_by_mean_diagnostic_only':compact(min(aug,key=lambda r:r['comparisons']['bestpure']['mean_ratio'])),
        'best_matched_gain_by_head':{h:compact(min([r for r in aug if r['config']['head']==h],key=lambda r:r['comparisons']['matched_none']['mean_ratio'])) for h in ['point','mq','normal']},
        'failures':failures,'confirmation_evaluated':False,
        'warning':'Diagnostic best-by-mean rows are not automatically eligible; no post-result ensemble or reselection'}
    a.write_json(m.ROOT/'runs/summary.json',report)
    with (m.ROOT/'runs/all_comparisons.csv').open('w',newline='',encoding='utf-8-sig') as f:
        columns=['id','reference','mean_gain_percent','improved_metrics','winning_windows','worst_metric_regression_percent','MAE','RMSE','MAPE','M3','M6']
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        for row in rows:
            for reference,x in row['comparisons'].items():writer.writerow(dict(id=row['id'],reference=reference,
                **{key:x[key] for key in columns[2:6]},**x['mean_metric_gain_percent']))
    print(json.dumps({'best':best['id'],'bestpure_gain':best['comparisons']['bestpure']['mean_gain_percent'],
        'frozen':report['frozen_ids'],'failure_rows':len(failures)}))


if __name__=='__main__':main()
