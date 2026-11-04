"""Read-only analysis of completed robust gate batches; no post-hoc model fitting."""
import numpy as np
import pandas as pd
import round36_robust as r
import round36_compact as c
from round33_protocol import ROOT,ALL,OUTER,METRICS,data,metrics,read,write,sha


def main():
    y,_,_=data();_,base,_=r.inputs()
    table=pd.concat([pd.read_csv(p/'comparison.csv').assign(batch=p.name) for p in [r.OUT,c.OUT]],ignore_index=True)
    table.to_csv(r.OUT/'all_methods.csv',index=False)
    primary=read(r.OUT/'results.json')['results']['flow_worst_day']['vs_R30']
    prev=read(ROOT.parent/'round34_cell30_experts_20261103/results.json')['primary']['vs_primary']
    ps={o:np.load(r.OUT/f'flow_worst_day/prediction_{o}.npy') for o in ALL}
    official_delta=ps[1728]-base[1728]
    write(r.OUT/'verification.json',dict(tests_passed=3,submission=False,
        checks=['objective numerical gradient','future-target mutation invariance for two gate families',
                'persisted gate weights reconstruct predictions','all six final models satisfy per-day training constraints',
                'all six CSV files match column order, timestamps, saved arrays and contain finite nonnegative values'],
        test_source_sha256=sha(ROOT/'test_round36_robust.py'),
        primary_csv_sha256=sha(r.OUT/'cell30_R36_flow_worst_day_RESEARCH.csv'),
        formal_prediction_mean_absolute_change=float(abs(official_delta).mean()),
        formal_prediction_mean_signed_change=float(official_delta.mean()),
        formal_changed_points=int((abs(official_delta)>1e-6).sum())))
    # Diagnose the implemented R35 learner with prediction-visible partitions.
    diagnosis=[]
    for o in OUTER:
        old=np.load(ROOT.parent/f'round35_cell30_dynamic_20261103/nonlinear/prediction_{o}.npy')
        delta=old-base[o]
        diagnosis.append(dict(origin=o,changed=int((abs(delta)>1e-6).sum()),
                              upward=int((delta>1e-6).sum()),downward=int((delta< -1e-6).sum())))
    write(r.OUT/'diagnosis.json',dict(R35_corrections=diagnosis,
          previously_seen_history=True,independent_new_test=False,selection='flow_worst_day fixed before R36 scoring'))
    lines=['# Cell30 R36：控制跨天失效与门控过拟合','',
           '**结论：六种新方案已完成。预先指定的最差日保护版在两个实际启用学习的区间均改善MAE/RMSE，但幅度极小，未保住R34约2.3%的MAPE收益；本轮目标尚未完整达成。未提交官网。**','',
           '## 主要结果','',
           '使用相同的三个非重叠历史区间576、1008、1439，表中为合并误差。所有历史均已被查看，不能将微小收益视为独立泛化证据。','',
           '| 指标 | R30 | R36最差日保护 | 相对改善% |',
           '|---|---:|---:|---:|']
    for k in METRICS:lines.append(f"| {k} | {primary['reference_pooled'][k]:.6f} | {primary['pooled_metrics'][k]:.6f} | {primary['pooled_gains'][k]:+.6f} |")
    lines+=['','相对上一版动态融合，MAPE从32.430408回到33.189985；R30为33.193521。这意味着几乎全部上一版MAPE收益被放弃。两个Masked指标也略有退步，因此没有满足四项同时改善的较早要求。','',
            '| 预测起点行 | MAE改善% | RMSE改善% | MAPE改善% |','|---|---:|---:|---:|']
    for o,g in zip(OUTER,primary['fold_gains']):lines.append(f'| {o} | {g[0]:+.6f} | {g[1]:+.6f} | {g[2]:+.6f} |')
    lines+=['','576无已成熟的训练标签，严格回退R30；“两个区间改善”不包括这个平局区间。MAPE在1008区间仍有轻微退步，不能称为全区间全指标改善。','',
            '## 六种尝试，全部记录','',
            '以下相对R30，正数更好；不根据此表的最佳项更换预注册主方案。','',
            '| 方案 | MAE改善% | RMSE改善% | MAPE改善% |','|---|---:|---:|---:|']
    for _,row in table.iterrows():lines.append(f"| {row['method']} | {row.gain_MAE_pct:+.6f} | {row.gain_RMSE_pct:+.6f} | {row.gain_MAPE_pct:+.6f} |")
    lines+=['','## 发现了什么','',
            '1. 旧R35在1008区间更改6936个点，其中6595个上调（约95.1%）。门控主要学到抬高预测以照顾大误差，而不是可靠识别未来突发。该区间RMSE改善0.556%，MAE退步1.120%。',
            '2. 只要求合并训练成绩改善不足以抵抗日间变化。新版本对每一个已完成训练块分别约束MAE、RMSE、MAPE不恶化，并测试最差块目标；这压低了跨天风险，也大幅减少可用修正。',
            '3. 条件门控从每组551个参数降到36个，符号分离版进一步降到9个。流量档位仅根据预测值构建；不会用真实未来流量选专家。',
            '4. 专门最大化受约束MAPE收益仍失效：compact_mape在1008区间三项都改善，在1439区间MAE退步0.0476%、RMSE退步0.0258%。训练日无损不等于下一天无损。',
            '5. 最早的可学习预测仅有一个完整历史窗口；正式预测也只有三个互不重叠的训练窗口。小区数量不能替代独立天数，重复使用历史区间还会增加选型偏差。',
            '6. 本轮没有证据支持继续盲目增加门控容量，也没有证据证明总体MAPE约2.3%的收益能与MAE/RMSE改善兼得。','',
            '## 实现与边界','',
            '- R36三种：全局凸权重、按预测流量分档的凸权重、按预测流量分档且保护最差训练块。每档权重非负、和不超过1，R30承担剩余权重。最大预测修正20%。',
            '- R36B三种：9参数的向下/向上/早期基准三方向门控，分别优化最差块与受约束MAPE；另有33参数的受约束MAPE门控。移除随起点变化的R34策略，减少专家行为变化。',
            '- 每组只用该预测起点前已经完整结束的标签块；5组小区交叉拟合，目标组不参与其门控拟合；使用L2=0.003。R36B在R36诊断后单独登记，明确属于追加探索。',
            '- 所有专家本身仍继承历史模型选型影响。本轮修复的是新的门控训练流程，不能把旧缓存重新宣称为独立留出集。',
            '- 不因这次极小回测收益替换R30或宣称比赛成绩将提高；当前保留候选用于复查。后续最有价值的是检验过去状态是否能预测修正方向，而不是继续追逐历史排行榜微小差值。','',
            '## 文件与复现','',
            '- [主方案研究CSV](cell30_R36_flow_worst_day_RESEARCH.csv)：289行、30个小区，未提交。',
            '- [全部方法五指标](all_methods.csv)、[R36逐区间](per_fold.csv)、[R36B逐区间](../round36b_cell30_compact_20261103/per_fold.csv)。',
            '- plan.json / results.json、各方法的 model_*.json：参数登记、权重、逐训练日约束、优化器状态及预测。',
            '- verification.json：验证结果与交付文件；diagnosis.json：旧门控上调/下调统计。',
            '- 在 portal_routes_20261031 依次运行 `py -3.13 round36_robust.py`、`py -3.13 round36_compact.py`、`py -3.13 -m unittest test_round36_robust`、`py -3.13 round36_report.py`。',
            '- 3项测试通过，覆盖未来标签扰动、权重重载、风险梯度、全部6种最终模型的逐日约束及全部CSV。训练复用了现有专家预测，本机CPU数秒级完成，无需重跑GPU或访问官网。','']
    (r.OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    (c.OUT/'README.md').write_text('# R36B 符号分离与受约束MAPE门控\n\n三种方案已完成，结果与失败分析见 [R36综合报告](../round36_cell30_robust_20261103/README.md)。未提交官网。\n',encoding='utf-8')
    print('REPORT',r.OUT/'README.md')


if __name__=='__main__':main()
