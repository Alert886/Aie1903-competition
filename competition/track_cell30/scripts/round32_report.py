"""Separate detection improvements, point-forecast results, and the existing best."""
import round32_bursts as core
from round32_bursts import *

def main():
    rows=[];summaries=[]
    for branch in ['', 'dense']:
        folder=OUT/branch;screen=read(folder/'screen.json');assert screen['complete']
        rows.extend(dict(branch=branch or 'hourly',**r) for r in screen['rows'])
        classification=read(folder/'classification.json')
        for cfg in sorted(set(r['config'] for r in classification)):
            for step in sorted(set(r['step'] for r in classification)):
                for band,mode in itertools.product(['0-1h','1-6h','6-24h','all'],['static','full']):
                    part=[r for r in classification if r['config']==cfg and r['step']==step and r['band']==band and r['mode']==mode]
                    summaries.append(dict(branch=branch or 'hourly',config=cfg,step=step,band=band,mode=mode,
                        **{k:float(np.mean([r[k] for r in part])) for k in ['auc','brier','constant_prior_brier','precision_top10','recall_top10']},
                        reduction='unweighted mean of six overlapping forecast folds'))
    horizon=read(OUT/'horizon/screen.json');assert horizon['complete']
    for r in horizon['rows']:
        for mode in ['direct','guarded']:
            rows.append(dict(branch='horizon',name=r['name']+'_'+mode,guard=mode,report=r[mode]))
    old=read(ROOT.parent/'round30_cell30_dual_20261103/comparison.json')
    current=max(old['rows'],key=lambda r:min(r['report']['gains'].values()))
    old31=read(ROOT.parent/'round31_cell30_20261103/comparison.json')
    other=max(old31['rows'],key=lambda r:min(r['report']['gains'].values()))
    current=max([current,other],key=lambda r:min(r['report']['gains'].values()))
    # Unguarded ablations do not replace the earlier research candidate.
    eligible=[r for r in rows if r['guard']=='guarded' and r['report']['fold_wins']>=4 and min(r['report']['gains'].values())>0]
    overall=max([current]+eligible,key=lambda r:min(r['report']['gains'].values()))
    target=[r for r in eligible if r['report']['reaches_target']]
    write(OUT/'comparison.json',dict(rows=rows,classification=summaries,previous_balanced_candidate=current,current_balanced_candidate=overall,
        target_candidates=target,official_scores_used=False,complete=True))
    write(OUT/'decision.json',dict(target_reached=bool(target),qualified_csvs=[],current_candidate_name=overall['name'],
        current_gains=overall['report']['gains'],reference='Round11',automatic_submission=False,previous_csv_unchanged=True))
    def get(band,mode):return next(r for r in summaries if r['branch']=='dense' and r['band']==band and r['mode']==mode)
    best_direct=max([r for r in rows if r['guard']=='direct'],key=lambda r:min(r['report']['gains'].values()))
    best_guarded=max([r for r in rows if r['guard']=='guarded'],key=lambda r:min(r['report']['gains'].values()))
    budget=read(OUT/'early_error_budget.json')['rows'][0]['report']
    text=['# Cell30 Round32：局部突发、状态变化与当前进度','',
        '**未达到MAE、RMSE各改善5%；未提交比赛，没有替换既有参赛CSV。**' if not target else '**发现历史目标候选；未提交比赛，仍需独立检验。**','',
        '## 目前累计改善','',
        f"当前兼顾两项的研究候选仍为`{overall['name']}`。这是同一模型的六折历史结果，不是将两个单项冠军的分数拼在一起。",'',
        '|指标|Round11六折均值|当前候选六折均值|逐折相对误差平均下降|','|---|---:|---:|---:|']
    reference=read(ROOT.parent/'round29_cell30_dual_20261103/dual_selection.json')['reference_mean_metrics']
    for k in KEYS[:2]:text.append('|%s|%.6f|%.6f|%.6f%%|'%(k,reference[k],overall['report']['mean_metrics'][k],overall['report']['gains'][k]))
    text+=['',f"{overall['report']['fold_wins']}/6区间双指标平均误差下降。当前参赛CSV仍为先前交付的Round29；本表的Round30研究候选未自动导出或提交。",'',
        '## 这轮做了什么','',
        '- 异常标签为未来真实流量超过max(100万,1.5×起点前可见同钟点几何均值)。阈值事先可算，真实标签仅训练或事后评价使用。',
        '- 先判断异常概率，再分别学习正常/异常状态的条件分位数与均值；从混合CDF求中位数或双风险决策，不能把两个中位数的平均当成混合中位数。',
        '- 静态分类器与完整状态分类器对照；后者增加近期波动、斜率、超阈持续时间、同步异常和前日偏差。两分类器共用幅度模型，状态差值路线只注入分类器带来的新增修正。',
        '- 首轮标签按小时抽样。发现它只覆盖每小时一个5分钟相位后，补测前两小时密集标签、后段轮换相位，并分三个预测距离训练分类器。',
        '- 基础48组、密集采样12组、限制生效时长8组，分别保存direct与guarded，共136份方案结果。476个小型树模型（包含内验证与全历史重拟合）均保存。','',
        '## 是否识别出了局部突发','',
        '下表为密集采样后7叶、128轮模型的六折均值。AUC越高越好，Brier越低越好；报警精确率按每折概率最高的10%预测点计算，不用未来标签挑报警。','',
        '|预测范围|静态AUC|状态AUC|静态Brier|状态Brier|状态报警精确率|','|---|---:|---:|---:|---:|---:|']
    for band in ['0-1h','1-6h','6-24h']:
        a=get(band,'static');b=get(band,'full');text.append('|%s|%.4f|%.4f|%.6f|%.6f|%.2f%%|'%(band,a['auc'],b['auc'],a['brier'],b['brier'],100*b['precision_top10']))
    text+=['',
        '近期状态信息对前1小时的排序和概率误差有帮助；1至6小时虽排序略好，Brier反而变差，不能仅凭AUC称其更可靠；6小时后几乎没有增益。前1小时排名最高的10%报警中约60%仍不是真异常，所以直接把这些点全部抬高会损害MAE。','',
        '## 为什么还不能达到两项各5%','',
        '强信号主要集中在很短的前段。将前1小时的预测直接替换为真实值、其余完全不变，仅是不可部署的误差预算诊断：MAE最多改善约%.3f%%、RMSE约%.3f%%；原始均值口径约%.3f%%/%.3f%%。因此，只解决前1小时，即便完美，也不足以同时满足本轮5%%目标。这个结论只限制“其他时段不变”的路线，不是所有算法的精度上界。'%(budget['gains']['MAE'],budget['gains']['RMSE'],budget['raw_gains']['MAE'],budget['raw_gains']['RMSE']),'',
        '实际点预测的新分支尚未超过当前研究候选；检测能力改善不等于289步整体误差同步显著下降。','',
        '|本轮内部代表|MAE改善|RMSE改善|改善区间|','|---|---:|---:|---:|']
    for label,row in [('不做部署回退的诊断',best_direct),('经过时间检查的候选',best_guarded)]:
        r=row['report'];text.append('|%s：%s|%.6f%%|%.6f%%|%d/6|'%(label,row['name'],r['gains']['MAE'],r['gains']['RMSE'],r['fold_wins']))
    text+=['','## 防止过拟合与复现','',
        '外层每次预测固定289步，不滚动读取这289步的任何新真值。每折只用此前成熟标签；内验证按目标时间切出最后三分之一，只用已成熟Round11参考；没有可比历史则回退。内验证分类模型较早拟合，外层预测模型再用全部成熟历史重拟合。所有回测历史已反复使用且重叠，不能视为独立盲测。',
        '初版部署检查曾错误地使用季节预测作参照；已统一改为Round11，旧结果保存在superseded_proxy_validation，不能晋级，训练模型未变。',
        '代码入口：round32_bursts.py、round32_dense.py、round32_horizon.py、round32_report.py、round32_verify.py。依赖原工作区的common、Round30原始特征和冻结预测输入。所有模型、概率、条件分布、配置、日志及正式预测数组已保存，详见verification.json。','']
    (OUT/'README.md').write_text('\n'.join(text),encoding='utf-8')
    print('REPORT32',len(rows),'targets',len(target),'current',overall['report']['gains'],flush=True)

if __name__=='__main__':main()
