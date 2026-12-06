"""Audit feasibility of a Sunday holdout and compare observed same-clock traffic.

No forecasts are scored against training Sundays and no models are fitted.
"""
import numpy as np
import pandas as pd
from round33_protocol import ROOT,H,data,write,sha

OUT=ROOT.parent/'round39_cell30_weekend_audit_20261103'


def main():
    OUT.mkdir(exist_ok=True);y,train,test=data()
    ts=pd.to_datetime(train.iloc[:,0]);future=pd.to_datetime(test.iloc[:,0])
    sunday_date=pd.Timestamp('2024-12-01')
    sunday_origin=sunday_date-pd.Timedelta(minutes=10)
    loc=np.flatnonzero(ts==sunday_origin);assert loc.tolist()==[0]
    assert ts.iloc[H-1]==sunday_date+pd.Timedelta(hours=23,minutes=50)
    # Use exactly the clocks available on all five weekdays; Friday ends 23:45.
    clocks=ts.dt.hour*60+ts.dt.minute
    dates=[pd.Timestamp('2024-12-01')+pd.Timedelta(days=i) for i in range(6)]
    daily={}
    for day in dates:
        mask=ts.dt.normalize()==day
        daily[str(day.date())]=pd.DataFrame(y[mask],index=clocks[mask],columns=train.columns[1:])
    common=sorted(set.intersection(*[set(d.index) for d in daily.values()]))
    assert len(common)==286 and common[0]==0 and common[-1]==1425
    sun=daily['2024-12-01'].loc[common].to_numpy()
    weekdays=np.stack([daily[str(d.date())].loc[common].to_numpy() for d in dates[1:]])
    avg=weekdays.mean(0)
    # Official-period forecast profile is descriptive only, not a Sunday score.
    pred=np.load(ROOT.parent/'round36_cell30_robust_20261103/flow_worst_day/prediction_1728.npy')
    fm=(future.dt.normalize()==pd.Timestamp('2024-12-07')) & ((future.dt.hour*60+future.dt.minute).isin(common))
    pp=pred[fm];assert pp.shape==sun.shape
    rows=[]
    for label,lo,hi in [('全天共同时间',0,1440),('00:00–05:55',0,360),('06:00–11:55',360,720),
                        ('12:00–17:55',720,1080),('18:00–23:45',1080,1440)]:
        mask=(np.array(common)>=lo)&(np.array(common)<hi)
        a=sun[mask];b=weekdays[:,mask];p=pp[mask]
        rows.append(dict(period=label,points_per_cell=int(mask.sum()),
            sunday_mean=float(a.mean()),weekday_mean=float(b.mean()),difference=float(a.mean()-b.mean()),
            sunday_median=float(np.median(a)),weekday_median=float(np.median(b)),
            sunday_high_points=int((a>=1e6).sum()),weekday_high_points_per_day=float((b>=1e6).sum()/5),
            R36_saturday_forecast_mean=float(p.mean())))
    pd.DataFrame(rows).to_csv(OUT/'same_clock_comparison.csv',index=False)
    per_cell=pd.DataFrame(dict(cell=train.columns[1:],sunday_mean=sun.mean(0),weekday_mean=weekdays.mean((0,1))))
    per_cell['difference']=per_cell.sunday_mean-per_cell.weekday_mean
    per_cell.to_csv(OUT/'per_cell.csv',index=False)
    profiles=pd.DataFrame(dict(minute_of_day=common,sunday_network_total=sun.sum(1),
        weekday_mean_network_total=avg.sum(1),R36_saturday_forecast_total=pp.sum(1)))
    profiles.to_csv(OUT/'profiles.csv',index=False)
    write(OUT/'feasibility.json',dict(train_start=str(ts.iloc[0]),train_end=str(ts.iloc[-1]),
        official_forecast_start=str(future.iloc[0]),official_forecast_end=str(future.iloc[-1]),
        sunday_same_clock_start=str(sunday_origin),sunday_same_clock_end=str(ts.iloc[H-1]),
        context_rows_before_same_clock_sunday_origin=0,context_rows_before_sunday_midnight=2,
        valid_comparable_sunday_backtest=False,reason='No preceding training history for Sunday',
        sunday_sample_days=1,weekday_sample_days=5,common_clock_points=286,
        saturday_truth_available=False,new_model_scores_computed=False,model_training=False,submission=False,
        sunday_cells_lower_than_weekday_mean=int((per_cell.difference<0).sum()),
        data_sha256=sha(ROOT/'data/cell30/cell_30_train.csv')))
    lines=['# 周日同钟点验证可行性与流量对照','',
           '**结论：只有一个完整周日，且它位于训练文件最前端。按官网相同起点做周日预测没有前置历史，无法进行与官网条件相当的R36回测。本报告仅分析已知真实流量，不生成伪回测分数。**','',
           '## 时间条件','',
           '- 数据从2024-11-30（周六）23:50开始，到2024-12-06（周五）23:45结束。',
           '- 官网任务是2024-12-06 23:50至12-07 23:50，共289点。',
           '- 对应周日的同钟点窗口为2024-11-30 23:50至12-01 23:50，起点是文件第0行，前置历史0条。',
           '- 从12-01零点开始也只有2条前置历史；从12-01 23:50开始虽有288条历史，预测的主体已是周一，不能冒充周日回测。',
           '- 本地两份Cell30训练文件哈希一致，没有从另一个副本找到更早记录。',
           '- R36和现有自训练专家已用过周日数据；用周一至周五拟合后反向预测周日，会违反时间因果。简单把官网预测曲线与周日真实值同钟点相减，也只是跨日期曲线差异，不是模型预测误差。','',
           '## 同钟点真实流量比较','',
           '对齐周日与周一至周五共同具备的00:00–23:45，共286个钟点×30个小区。工作日列对五天等权平均；以下均为原数据流量单位，无人为补点。','',
           '| 时段 | 周日平均流量 | 工作日平均流量 | 周日减工作日 |',
           '|---|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['period']} | {r['sunday_mean']:.4f} | {r['weekday_mean']:.4f} | {r['difference']:+.4f} |")
    lines+=['',f"30个小区中，有{int((per_cell.difference<0).sum())}个小区的周日同钟点平均流量低于工作日平均。只能描述这一个周日，不能据此估计稳定的周末效应。",'',
            '## 能否与官网分数对照','',
            '不能提供公平的“周日五项成绩减官网五项成绩”：缺少周日前历史，也没有官网周六真实标签。官网现有五项聚合指标无法反推出周六各时刻流量，因此不能验证分数差距究竟有多少来自周末。',
            '若要可靠检验该假设，需要周日之前的历史，或另一段有足够前置历史的周末。此时应在预测起点冻结所有训练、特征和权重，再评分289步。现有数据下保持因果回测，并把周末差异作为未被验证的泛化风险。','',
            '## 文件','',
            '- same_clock_comparison.csv：真实流量同钟点对照；附带R36周六预测的平均流量，仅供曲线描述，不是实测周六流量。',
            '- per_cell.csv：30个小区各自的周日/工作日平均流量。',
            '- profiles.csv：286个钟点的全网真实流量与预测曲线。',
            '- feasibility.json：日期、前置历史数量和评测限制。',
            '- 复现：在portal_routes_20261031运行 `py -3.13 round39_weekend_audit.py`。未修改模型、未提交官网。','']
    (OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    print(pd.DataFrame(rows).to_string(index=False));print('CELLS_LOWER',int((per_cell.difference<0).sum()))


if __name__=='__main__':main()
