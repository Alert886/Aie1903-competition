"""Record user-provided official feedback separately from all model-fitting data."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT,METRICS,read,write,sha
from round37_protect import OUT


def main():
    old=np.array([430505.3302,865587.7932,37.7212,31.4184,26.1219])
    new=np.array([430236.7161,865266.4184,37.6731,31.4132,26.1280])
    result=read(ROOT.parent/'round36_cell30_robust_20261103/results.json')['results']['flow_worst_day']['vs_R30']
    gains=100*(1-new/old);hg=np.array([result['pooled_gains'][k] for k in METRICS])
    official=pd.DataFrame(dict(metric=METRICS,R30_official=old,R36_official=new,
        error_difference=new-old,official_gain_pct=gains,historical_gain_pct=hg,gain_difference_percentage_points=gains-hg))
    official.to_csv(OUT/'official_R30_R36_comparison.csv',index=False)
    write(OUT/'official_feedback.json',dict(source='user-provided screenshot',
        screenshot='C:/Users/poror/AppData/Local/Temp/codex-clipboard-657aeab7-cdad-438b-b708-f5ad27a47008.png',
        track='Cell30',evaluation_version='aie1903-pdf-1',
        records=[dict(file='cell30_MAE_RMSE_BALANCED_R30.csv',submitted_at='2026-11-03 21:30:54',scores=dict(zip(METRICS,old.tolist()))),
                 dict(file='cell30_R36_flow_worst_day_RESEARCH.csv',submitted_at='2026-11-03 22:44:07',scores=dict(zip(METRICS,new.tolist())))],
        used_in_training=False))
    r=read(OUT/'results.json')['results'];table=pd.read_csv(OUT/'comparison.csv')
    verification=dict(tests_passed=3,checks=['five-metric gradient including empty masks','future-target mutation invariance',
        'saved model reconstruction','all three final models satisfy per-training-day five-metric constraints','all three CSV contents checked'],
        file_hashes={p.name:sha(p) for p in OUT.glob('cell30_R37_*_RESEARCH.csv')},submission=False,
        primary='five_guard',primary_historical_four_metric_improvement=False,
        secondary_five_minimax_has_four_pooled_improvements=True,
        secondary_does_not_have_four_improvements_on_majority_windows=True,
        recommendation='retain officially evaluated R36; R37 remains exploratory')
    write(OUT/'verification.json',verification)
    lines=['# Cell30：R36官网反馈与R37五指标保护实验','',
           '**官网结果：R36相对R30四项改善，Masked ≥100万轻微退步。R37已完成三种实验；尚未解决高流量Masked指标的跨天退步，不自动替换R36，不提交官网。**','',
           '## 官网实测对照','',
           '来源：用户提供的2026-11-03截图。相对改善率=100×(1−新误差/旧误差)，正数更好。','',
           '| 指标 | R30官网 | R36官网 | 实际改善% | 历史改善% |',
           '|---|---:|---:|---:|---:|']
    for i,k in enumerate(METRICS):lines.append(f'| {k} | {old[i]:.4f} | {new[i]:.4f} | {gains[i]:+.6f} | {hg[i]:+.6f} |')
    lines+=['','MAE减少268.6141，RMSE减少321.3748。百万Masked仅增加0.0061个指标单位，属于轻微退步。','',
            '前三项方向与回测一致，但实际改善幅度不同；Masked ≥30万的方向反转。Masked ≥100万的退步方向一致。单次结果不能估计可靠的回测—官网换算系数，更不能把后续回测改善倍乘到官网分数。','',
            '历史验证覆盖三个不同起点，官网覆盖另一个未来区间。绝对数值不同不等于公式算错；此处仍存在日期分布差异和反复研究历史造成的选型偏差。此次对照验证了R36在这一个官网区间有效，没有证明今后都有效。','',
            '## 针对性修改','',
            '1. 将已提交的R36冻结为本轮修正基准，R30继续作为旁路对照，保留全部文件。',
            '2. 从训练日仅约束MAE/RMSE/MAPE，改为逐训练日约束全部五项指标。真实高流量掩码只在已知训练标签上计算；预测时仅使用预测值的流量分档。',
            '3. five_guard：五指标均受保护，目标是前三项中最差的归一化误差；five_minimax：目标改为五项中最差误差；tail_retract：用一个参数将预测高流量部分的R36修正退回R30。',
            '4. 新的专家修正上限10%，L2=0.003；仍按时间清除未成熟标签，使用5组小区交叉拟合。原生专家预测缓存复用，无需重新跑GPU。',
            '5. 官网分数保存在单独反馈文件中，不进入门控损失、梯度、权重拟合或预测特征。','',
            '## 新实验回测：相对R36','',
            '| 方案 | MAE改善% | RMSE改善% | MAPE改善% | Masked ≥30万改善% | Masked ≥100万改善% |',
            '|---|---:|---:|---:|---:|---:|']
    for _,row in table.iterrows():
        lines.append('| '+row['method']+' | '+' | '.join(f"{row['vs_R36_'+k+'_pct']:+.6f}" for k in METRICS)+' |')
    lines+=['','five_minimax有四项合并指标改善，但幅度均不足0.01%；高流量Masked仍退步0.005334%。预注册主方案five_guard只改善前三项，两个Masked都退步。tail_retract最终权重为0，正式CSV与R36等价，不应作为新候选重复提交。','',
            '## 五指标门控的逐区间表现（相对R36）','',
            '| 起点行 | MAE改善% | RMSE改善% | MAPE改善% | Masked ≥30万改善% | Masked ≥100万改善% |',
            '|---|---:|---:|---:|---:|---:|']
    a=r['five_minimax']['vs_R36']
    for o,g in zip(a['origins'],a['fold_gains']):lines.append('| '+str(o)+' | '+' | '.join(f'{v:+.6f}' for v in g)+' |')
    lines+=['','576为冷启动平局；1008仅两项改善，1439三项改善。因此不能把“四项平均改善”描述成“大部分区间四项改善”，也不足以认定R37优于R36。','',
            '## 结论与交付','',
            '- 五指标训练约束全部通过，但下一天仍可能违反：训练日约束不是未知未来的保证。眼下更像是权重选择的日间不稳定，而不是评分公式或CSV排列错误。',
            '- 保留R36作为已经取得官网四项改善的版本。R37保留为研究分支，不自动晋升；先不为极小历史差异消耗提交机会。',
            '- [官网对照CSV](official_R30_R36_comparison.csv)、[全部新实验指标](comparison.csv)、[逐区间指标](per_fold.csv)。',
            '- 各方法目录保存每个起点的权重、训练窗口、优化器状态、约束值和预测。正式CSV为cell30_R37_*_RESEARCH.csv，均未提交。',
            '- 复现：在portal_routes_20261031执行 `py -3.13 round37_protect.py`、`py -3.13 -m unittest test_round37_protect`、`py -3.13 round37_report.py`。',
            '- 3项测试通过，覆盖五指标梯度、空掩码、未来标签扰动、权重重载、全部最终模型训练日约束及全部CSV格式。','']
    (OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    print(official.to_string(index=False));print('REPORT',OUT/'README.md')


if __name__=='__main__':main()
