from pathlib import Path
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent
result=json.loads((ROOT/'comparison.json').read_text(encoding='utf-8'))
train=pd.read_csv(PARENT/'lstm_scratch/data/cell_217_train.csv').iloc[:,1:].to_numpy()

def independent(y,p):
    error=np.abs(y-p)
    return np.array([error.mean(),np.sqrt((error**2).mean()),
                     100*(error/y).mean(),100*(error[y>=300000]/y[y>=300000]).mean(),
                     100*(error[y>=1000000]/y[y>=1000000]).mean()])

ratios=[]
for row in result['folds']:
    if row['reference']!='initial_aligned_fusion':continue
    origin=row['origin'];truth=train[origin:origin+289]
    original=np.load(PARENT/f'lstm_scratch/runs/main/reference/fusion_{origin}.npy')
    current=np.load(PARENT/f'accuracy_shape_next/runs/joint_final/all_g5_weakest/{origin}.npy')
    ratio=independent(truth,current)/independent(truth,original)
    np.testing.assert_allclose(ratio,row['ratios'],rtol=1e-12)
    ratios.append(ratio)
gain=float(100*(1-np.mean(ratios)))
np.testing.assert_allclose(gain,result['results'][0]['mean_gain_percent'],rtol=1e-12)
verification={'checked_origins':len(ratios),'independent_mean_gain_percent':gain,
              'metric_match_tolerance':1e-12,'executed_at':datetime.now(timezone.utc).isoformat()}
(ROOT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')

source={'label':'217小区固定预测回测',
        'files':[{'label':'初始融合 reference/manifest.json'},{'label':'当前候选 retention_decision.json'},
                 {'label':'cell_217_train.csv'},{'label':'comparison.json'}],
        'metricDefinitions':[{'label':'平均相对误差下降',
                              'definition':'对相同起点的当前误差与基准误差求比，在六个起点和五项指标上等权平均，换算为下降百分比。'}],
        'filters':['217个小区','每个起点预测289个五分钟时间点','起点索引576、720、864、1008、1152、1439'],
        'caveats':result['limitations']+['班级其他团队的实际成绩未知；已测模型不能代表全班分布。'],
        'executedAt':verification['executed_at'],
        'evidenceFlow':[{'kind':'validation','title':'独立公式核对',
                         'detail':'六个起点重新读取初始与当前预测，直接按五指标公式计算，比值与主比较结果在1e-12相对容差内一致。'}]}
rows=[{'baseline':r['reference'],'mean_gain_percent':r['mean_gain_percent'],
       **r['metric_gain_percent']} for r in result['results']]
payload={'schemaVersion':1,'items':[{'id':'cumulative-comparison','title':'相对初始版本及已测基线的改善',
          'queries':[{'id':'aligned-six-origin-comparison','source':source,
                      'reportingPeriod':'六个历史预测起点：2024-12-02 23:00 至 2024-12-05 22:55',
                      'columns':['baseline','mean_gain_percent','MAE','RMSE','MAPE','M3','M6'],'rows':rows,
                      'methods':[{'language':'python','code':(ROOT/'compare.py').read_text(encoding='utf-8')}]}]}]}
(ROOT/'sources.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
print('INDEPENDENT_COMPARISON_VERIFIED',gain)
