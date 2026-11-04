"""Summarize saved weekday experiments without reading/re-scoring Sunday."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from round42_midrange import OUT,DATA,ALL,H,design,historic_q75
from round42_distribution import distribution_design,history_masses
from round33_protocol import ROOT,read,write

def main():
    stages=[('A',OUT),('B',OUT/'distribution_followup'),('C',OUT/'mean_objective_followup')]
    combined=pd.concat([pd.read_csv(p/'comparison.csv').assign(stage=n) for n,p in stages],ignore_index=True)
    combined.to_csv(OUT/'all_comparisons.csv',index=False)
    c=stages[-1][1];name='distribution_history';rec=read(c/'models.json')[name+'_1438']
    table=pd.read_csv(DATA);y=table.iloc[:,1:].to_numpy(float);o=1438
    t=np.load(OUT/f'predictions/Timestral/prediction_{o}.npy');l=np.load(OUT/f'predictions/pure_LSTM/prediction_{o}.npy')
    q=np.load(OUT/f'experts/timestral/{o}/quantiles.npy');levels=np.array(read(OUT/f'experts/timestral/{o}/complete.json')['levels'])
    d=distribution_design(t,l,q,levels,*history_masses(y,o),name)
    p=t.copy()
    for group in rec['groups']:
        cells=group['excluded_cells'];p[:,cells]+=1e6*(d[:,cells]@group['model']['weights'])
    np.testing.assert_allclose(p,np.load(c/f'predictions/{name}/prediction_{o}.npy'),rtol=1e-12,atol=1e-8)
    zeros=sum(abs(g['model']['weights'][1])<1e-8 for g in rec['groups'])
    write(OUT/'delivery.json',dict(research_candidate='C/distribution_history',promoted=False,reason='middle-range MAE improves in only one of three days; four of five final groups retract mid correction',
        final_mid_zero_groups=zeros,model_reload_replay_equal=True,sunday_retested=False,official_submission=False,
        new_lstm_runs=6,reused_lstm_checkpoints=2,pretrained_inference_origins=4,
        comparison_rows=len(combined),parameter_search=False,score_period='three disjoint weekday 289-step windows'))
    baseline=combined[(combined.stage=='A')&(combined.model=='Timestral')].iloc[0]
    candidate=combined[(combined.stage=='C')&(combined.model==name)].iloc[0]
    labels={'MAE':'整体 MAE','RMSE':'整体 RMSE','MAPE':'MAPE','MAPE_ge_300000':'Masked MAPE ≥30万',
        'MAPE_ge_1000000':'Masked MAPE ≥100万','middle_MAE':'真实30万–100万 MAE','middle_bias':'真实30万–100万平均偏差',
        'high_MAE':'真实百万以上 MAE','high_RMSE':'真实百万以上 RMSE'}
    rows='\n'.join(f'| {label} | {baseline[key]:,.4f} | {candidate[key]:,.4f} |' for key,label in labels.items())
    text='''# Cell30 R42：Timestral＋纯 LSTM，中段偏高修正

本轮出现了平均四项改善的研究分支，但未通过预登记的中段跨天稳定性条件，因此**不升级主方案、不提交、不重新评周日**。

## 具体结果

以下是三个互不重叠的工作日预测窗口拼接后的结果，都是本地开发回测；不同于 R41 的周日数据，也不是官网成绩估计。后三项官方指标仍按原评分函数输出数值。

| 指标 | Timestral 固定参考 | 分布＋历史门控，修正目标后 |
|---|---:|---:|
'''+rows+'''

该候选整体五指标中的四项改善，百万门槛 Masked 指标退步；三个窗口中两个平均相对误差下降。中段 MAE 的改善却仅发生在一个窗口：

| 起点（工作日矩阵行号） | Timestral 中段 MAE | 新候选中段 MAE |
|---|---:|---:|
| 432 | 323562.8919 | 323850.8046 |
| 721 | 250014.8682 | 240022.2779 |
| 1010 | 227355.3975 | 227722.5795 |

因此，平均收益不能解读为中段问题已经稳定解决。高流量 MAE、RMSE 相对 Timestral 保住了收益，但相对首轮高流量专用门控牺牲了一部分收益。两者的完整绝对数值见 all_comparisons.csv。

## 找到的问题与实验

1. **预测流量段与真实流量段错位。** 三个窗口内真实处于30万–100万的点分别有2759、2583、2508个，其中1096、708、625个被 Timestral 预测到百万以上。只压低“预测在30万–100万”的位置，无法覆盖这些错分点；而高流量门控还可能把它们继续抬高。
2. **首轮三种中段门控未解决问题。** 固定预测值三角门控、分位数保护、历史同钟点保护，均有平均收益，但中段跨天检查未通过。LSTM 高流量分支要求两专家均预测超过百万，其修正也有上限。
3. **第二轮改用分位数分布的流量段质量。** 以 Timestral 各分位数的权重近似落入中段/高段的概率质量，再结合仅用预测起点前数据计算的同钟点历史频率。这里没有假设这些概率已校准，也没有用真实未来流量做路由。允许纠正预测超过百万、但分布仍有较多中段质量的点。
4. **发现最坏项目标的停滞问题并修正。** 如果某个受保护指标不受当前修正影响，其误差比始终为1，最大误差比目标就无法下降，正则项会选择不修改。小例子确认：只修正中段、保持高段预测完全不变时，旧目标停在原点；改为平均归一化误差目标后，中段可以改善。所有逐训练日不退步约束、参数边界和正则强度仍保留。这个修正解除优化僵局，不保证跨天泛化。
5. **最终重拟合主动回退。** 修正后分布＋历史门控的五组系数中，四组的中段下调系数为0，另一组仅0.0133764。这是跨天证据不足的信号，不能把开发窗口均值进步包装成已验证的新最佳模型。

## 协议与复现

- 只读 R41 隔离后的1,438行工作日数据。没有读取或重新评分周日验证文件，也没有读取官网反馈作为训练标签。
- 三个前向窗口为 [432,721)、[721,1010)、[1010,1299)，每个289步。门控只能使用预测起点之前已经完整结束的窗口。最终起点1438，对应2024-12-06 23:50，输入无补造时间点。
- 纯 LSTM 仍使用同一结构、固定2,000步、种子42和1903：六次新训练，另复用两份已在相同工作日数据上训练的最终权重。每个权重均完成重载一致性和未来数据扰动检查。
- 门控最多两个系数，排除目标小区分组后拟合；中段下调和高段改动均有幅度上限。约束保护训练窗口内整体及高流量 MAE/RMSE、中段 MAE；这些约束不被当作对未来的保证。
- 六种门控结构分三阶段研究；第三阶段复用相同结构，只修正优化目标。没有扫神经网络超参数。三个工作日窗口已被重复用于诊断，所有后续结果都标为开发结果，不能称为新的独立验证。
- 预登记升级条件还要求中段 MAE 至少两个窗口改善，本轮没有候选满足全部条件。保留原方案和全部研究预测，不输出“新最佳参赛 CSV”。

代码在 ../portal_routes_20261031/：round42_worker.py、round42_midrange.py、round42_distribution.py、round42_mean_guard.py。各阶段 plan.json 记录事前条件，models.json 保存拟合系数，predictions/ 保存所有预测。source_initial/ 保存目标修正前的脚本，source_final/ 保存当前版本。

验证命令：`py -3.13 -m unittest test_round42_midrange -v`。已检查完整窗口边界、未来数据不影响历史特征、幅度与分位数保护、风险梯度、固定风险项不会阻塞中段改善。研究候选最终系数重载后重建预测一致。
'''
    (OUT/'README.md').write_text(text,encoding='utf-8')
    source=OUT/'source_final';source.mkdir(exist_ok=True)
    for name in ('round42_worker.py','round42_plan.py','round42_midrange.py','round42_distribution.py','round42_mean_guard.py','round42_report.py','test_round42_midrange.py'):
        (source/name).write_bytes((ROOT/name).read_bytes())
    print('REPORT',OUT/'README.md','SAVED_ROWS',len(combined),'FINAL_ZERO_GROUPS',zeros)

if __name__=='__main__':main()
