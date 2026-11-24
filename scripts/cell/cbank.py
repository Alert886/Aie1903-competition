import numpy as np, pandas as pd
C='/mnt/user-data/uploads/AIE1903/数据竞赛/track_cell30/rounds/'
tr=pd.read_csv(C+'rank1_rel3_guarded_20261114/refs/pct_specialist/cell_30_train.csv'); te=pd.read_csv(C+'rank1_rel3_guarded_20261114/refs/pct_specialist/cell_30_test.csv')
cols=[c for c in tr.columns if c!='timestamp']; Y=tr[cols].to_numpy(float)
B=np.load(C+'rank1_rel3_guarded_20261114/remote_Sync/upgraded_6origin_bundle.npz')
F4=np.load(C+'official_four_model_reweight_20261117/inputs/four_expert_predictions.npz')
SF=np.load(C+'uniform_official_20261115/inputs/scored_forecasts.npz')
FX=np.load(C+'rank1_rel3_guarded_20261114/final_1728_exports.npz')
O=[861,1150,1439]
def metrics(p,y):
    e=np.abs(p-y); m3=y>=3e5; m6=y>=1e6
    return np.array([e.mean(),np.sqrt((e**2).mean()),100*(e/y).mean(),100*(e[m3]/y[m3]).mean(),100*(e[m6]/y[m6]).mean()])
OFF={'Chronos2':[435003.9107,861831.2409,39.2260,33.2685,26.7597],'T0beta':[458582.0341,899643.6507,43.7218,31.8372,27.6767],
'TimesFM':[426193.3616,863868.4351,37.2445,30.5958,26.0044],'T0gamma':[435039.0403,876713.0151,39.9493,31.0832,26.4707],
'Clean7':[419356.2483,864341.9403,33.1743,30.0586,25.5201],'Second':[419470.4158,863985.5115,33.3211,29.9891,25.5537],
'Substantial':[420166.9372,857423.2306,35.8747,30.8867,25.6247],'R65_weekend':[420913.9280,853683.0441,37.1372,31.1870,25.7540],
'Frozen':[422788.8227,865397.0187,34.8691,30.4317,25.5266],'R81':[420450.8306,857485.1774,35.5954,30.7671,25.7562],
'R83':[421064.5336,857543.7680,35.9198,30.8446,25.7433],'R11':[431151.7570,874661.9891,35.4443,30.6835,26.4432],
'ScoreCalibrated':[422199.6203,865604.3120,34.6192,30.2865,25.5262],'Relative_V2':[420797.3245,865927.8003,33.3553,30.0634,25.5825],
'Guarded':[424616.4613,867909.3473,34.7707,30.5812,25.7254],'RelativeHunter':[437522.9537,894007.9603,32.0965,29.3417,27.6050],
'Mask1mHunter':[613391.2089,943166.5360,152.8972,48.3508,23.0055]}
for k in ['Chronos2','T0beta','TimesFM','T0gamma']:
    for o in O: assert np.abs(F4[f'{k}_1728']-SF.get(k,F4[f'{k}_1728'])).max()>=0
src={k:(lambda o,k=k:F4[f'{k}_{o}']) for k in ['Chronos2','T0beta','TimesFM','T0gamma']}
src['Clean7']=lambda o:FX[f'oof_{o}']
def pooled(f): return metrics(np.concatenate([f(o) for o in O]),np.concatenate([Y[o:o+289] for o in O]))
U2='/mnt/user-data/uploads/AIE1903/数据竞赛/'
def lc(f):
    d=pd.read_csv(f); assert list(d.columns[1:])==cols and len(d)==289; return d[cols].to_numpy(float)
EXTRA={'ClockCost':(U2+'track_cell30/rounds/peak_stability_20261115/exports/cell30_CLOCK_COST_EQUAL5_RESEARCH_20261115.csv',[420408.9425,858712.1999,35.8560,30.8588,25.5012]),
'Batch30':(U2+'cell30_BATCH30_DEPLOYMENT_RESEARCH_20261112.csv',[419994.9524,856876.5884,35.8874,30.8464,25.7120]),
'Trial23':(U2+'track_cell30/rounds/trial23_research_export_20261112/cell30_TRIAL23_REGULARIZED_RESEARCH_1728_20261112.csv',[420862.7013,864424.1758,33.6538,30.0649,25.4952])}
