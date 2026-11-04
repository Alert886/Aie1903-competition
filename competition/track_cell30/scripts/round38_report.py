"""Describe all attempts and explicit tradeoffs, without interpreting backtests as portal scores."""
import numpy as np
import pandas as pd
import round38_tradeoffs as a
import round38_calibration as c
from round37_protect import load
from round33_protocol import METRICS,OUTER,ROOT,read,write,sha


def main():
    all_rows=pd.concat([pd.read_csv(p/'comparison.csv').assign(batch=p.name) for p in [a.OUT,c.OUT]],ignore_index=True)
    all_rows.to_csv(c.OUT/'all_twelve_methods.csv',index=False)
    result=read(c.OUT/'results.json')['results'];_,base,_=load()
    selected=['rmse_mape_high','relative_three']
    details={}
    for method in selected:
        p=np.load(c.OUT/f'{method}/prediction_1728.npy');difference=p-base[1728]
        details[method]=dict(csv=f'cell30_R38B_{method}_RESEARCH.csv',
            sha256=sha(c.OUT/f'cell30_R38B_{method}_RESEARCH.csv'),changed_points=int((abs(difference)>1e-6).sum()),
            mean_absolute_prediction_change=float(abs(difference).mean()),max_relative_prediction_change=float(np.max(abs(difference)/np.maximum(base[1728],1e-8))),
            target_win_windows=result[method]['target_wins'])
    write(c.OUT/'delivery.json',dict(candidates=details,tests_passed=3,submission=False,
        checks=['step 289 prefix-only historical probability','future-label invariance for two methods','saved-weight replay',
                'all twelve final models satisfy their training-risk caps','all twelve CSVs align and are finite/nonnegative'],
        interpretation='candidates highlighted after historical exploration; NOT an independent selection/test result',
        original_primary='mae_masked_pair; retained with all results; not silently replaced in plan',
        official_score_prediction=False,source_test_sha256=sha(ROOT/'test_round38_tradeoffs.py')))
    lines=['# Cell30 R38：跨天稳定性与明确的三指标取舍','',
           '**R36固定基准，共完成12种方案。新增分段校准得到两个值得保留的取舍分支；其目标三项在两个实际学习区间均改善，第三个区间冷启动回退。尚未进行官网评分，不保证官网改善。**','',
           '## 候选与代价','',
           '以下为三个非重叠历史窗口合并指标，相对R36的改善率。正数更好、负数更差。','',
           '| 指标 | R36 | 候选A：RMSE/MAPE/百万Masked优先 | A改善% | 候选B：三个相对误差优先 | B改善% |',
           '|---|---:|---:|---:|---:|---:|']
    x=result['rmse_mape_high']['vs_R36'];z=result['relative_three']['vs_R36']
    for k in METRICS:
        lines.append(f"| {k} | {x['reference_pooled'][k]:.6f} | {x['pooled_metrics'][k]:.6f} | {x['pooled_gains'][k]:+.6f} | {z['pooled_metrics'][k]:.6f} | {z['pooled_gains'][k]:+.6f} |")
    lines+=['','- **候选A**：合并指标四项改善，代价集中在Masked ≥30万（退步0.9504%）。MAE并非其重点优化项，但合并后略有改善。按本轮允许牺牲两项的偏好，优先保留这一分支作下一次可选验证。',
            '- **候选B**：MAPE和两个Masked指标都改善，百万Masked改善0.5837%；代价是MAE退步0.6797%、RMSE退步0.7905%。适合明确优先三个相对误差指标的取舍。',
            '- 这些是同一轮探索之后筛出的研究候选，不是独立测试胜出。原预注册主方案mae_masked_pair未达到目标，记录保留，不能将其替换成事先选定A的叙述。','',
            '## 跨天结果','',
            '| 候选 | 起点行 | MAE改善% | RMSE改善% | MAPE改善% | ≥30万改善% | ≥100万改善% |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for method in selected:
        rr=result[method]['vs_R36']
        for o,g in zip(OUTER,rr['fold_gains']):lines.append('| '+method+' | '+str(o)+' | '+' | '.join(f'{v:+.6f}' for v in g)+' |')
    lines+=['','A的目标三项在1008和1439均改善，但MAE在1008退步0.0292%；不能称为每个区间四项都改善。B的三个目标指标在这两个区间都改善，两个代价指标也都退步。576无已成熟标签，使用R36，属于平局而非胜出。','',
            '## 为什么换方法','',
            '- 百万Masked按真实值筛选，包含实际已过百万但预测低于百万的漏判。只修改预测已经超过百万的点，会漏掉这部分。',
            '- 预测100万至300万区间，历史上的Masked误差对上调与RMSE的需求存在冲突；全局统一上调很难兼顾。这里是历史诊断，不使用未来真实值进行推理路由。',
            '- 早先门控在多个专家之间找比例，仍可能把不稳定的专家偏差带入下一天。R38B直接对冻结的R36预测做低维校准，降低估计难度。','',
            '## 实现','',
            '第一批R38六种：历史同钟点高流量频率与预测值合成分档依据；分别试尺度修正、共识方向、专家凸权重；比较五项保护、相对误差三项、MAE/RMSE/百万Masked三项。保守两种退回零修正；其余未在两个学习区间稳定达成目标三项。',
            '第二批R38B六种：固定5个预测流量结点（10万、30万、100万、300万、1000万），只学习5个全局校准系数。按log预测值线性插值，乘性修正上限±15%；L2与相邻系数平滑惩罚均为0.001。它是校准层，不是新发明的预测网络。',
            '对每种包含百万Masked的三指标组合，优化各成熟训练日中最差的目标风险；目标三项在每个训练日不能退步，另外两项允许至多5%退步。5%是训练约束，不是对未知未来的保证；本次验证的代价另行完整报告。',
            '每个起点仅使用已完整结束的互不重叠289步窗口，采用5组小区交叉拟合，目标组不参与其系数训练。正式预测前共有三个成熟窗口。官网聚合分数没有进入损失、拟合或推理。','',
            '## 全部12种结果','',
            '| 批次/方案 | MAE改善% | RMSE改善% | MAPE改善% | ≥30万改善% | ≥100万改善% | 目标全胜窗口数 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for _,row in all_rows.iterrows():
        lines.append('| '+row['batch'].split('_')[0]+'/'+row['method']+' | '+' | '.join(f"{row['gain_'+k+'_pct']:+.6f}" for k in METRICS)+f" | {int(row['target_win_windows'])}/3 |")
    lines+=['','## 文件与验证','',
            '- [候选A CSV](cell30_R38B_rmse_mape_high_RESEARCH.csv)：优先保留四项平均改善分支。',
            '- [候选B CSV](cell30_R38B_relative_three_RESEARCH.csv)：明确牺牲MAE/RMSE，争取三个相对误差。',
            '- [全部12方案对照](all_twelve_methods.csv)、[R38B逐窗口](per_fold.csv)、[R38逐窗口](../round38_cell30_tradeoffs_20261103/per_fold.csv)。',
            '- 各方法目录保存每个起点的系数、训练区间、逐日约束、优化状态及原始预测；plan.json记录第二批追加探索前固定的配置。',
            '- 3项测试通过：第289步历史概率不读取未来；未来标签扰动不改预测；权重重载一致；全部12个最终模型的训练风险上限及CSV内容检查。',
            '- 复现：在portal_routes_20261031依次运行 `py -3.13 round38_tradeoffs.py`、`py -3.13 round38_calibration.py`、`py -3.13 -m unittest test_round38_tradeoffs`、`py -3.13 round38_report.py`。',
            '- 本轮只需CPU拟合小型校准层，复用了已完成的专家预测；没有重新消耗GPU训练或自动提交官网。','',
            '**限制**：所有历史窗口已被多轮研究；只有两个启用学习的主要验证窗口，没有足够独立天数证明稳定泛化。不可将表中改善率直接乘到R36官网分数上。','']
    (c.OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    (a.OUT/'README.md').write_text('# R38 第一批\n\n六种方案已完成，全部结果及后续分段校准见 [综合报告](../round38b_cell30_calibration_20261103/README.md)。未提交官网。\n',encoding='utf-8')
    print('REPORT',c.OUT/'README.md');print('CANDIDATES',details)


if __name__=='__main__':main()
