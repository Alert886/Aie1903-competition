"""Export the causal R34 gate candidate and document all completed gate experiments."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT,ALL,OUTER,METRICS,data,anchor,evaluate,read,write,sha
from round35_dynamic import OUT


def main():
    y,_,template=data();early=anchor()
    r34=ROOT.parent/'round34_cell30_experts_20261103'
    r30={o:np.load(ROOT.parent/f'round30_cell30_dual_20261103/decisions/timesfm_log_mae0.25_mix0.25/prediction_{o}.npy') for o in ALL}
    rows=[];selected=None
    specs=[('R34_'+m,r34/'gates'/m) for m in ['shrunk_historical_risk','linear_context_gate','nonlinear_fixed_features_gate']]
    specs+=[('R34_forward_selected',r34/'forward_selected')]+[('R35_'+m,OUT/m) for m in ['global','linear','nonlinear']]
    for name,folder in specs:
        ps={o:np.load(folder/f'prediction_{o}.npy') for o in ALL}
        a=evaluate(y,ps,r30);b=evaluate(y,ps,early)
        rows.append(dict(model=name,**a['pooled_metrics'],**{f'vs_R30_{k}_pct':v for k,v in a['pooled_gains'].items()},
                         **{f'vs_early_{k}_pct':v for k,v in b['pooled_gains'].items()},dual_wins_vs_R30=a['both_metric_fold_wins']))
        if name=='R34_forward_selected':selected=ps
    assert selected is not None
    frame=template.copy();frame.iloc[:,1:]=selected[1728]
    path=OUT/'cell30_DYNAMIC_GATE_R34_FORWARD_EXPERIMENTAL.csv'
    frame.to_csv(path,index=False,float_format='%.10f')
    check=pd.read_csv(path);v=check.iloc[:,1:].to_numpy()
    assert check.shape==(289,31) and list(check)==list(template) and check.iloc[:,0].equals(template.iloc[:,0])
    assert np.isfinite(v).all() and (v>=0).all()
    np.testing.assert_allclose(v,selected[1728],rtol=1e-10,atol=1e-8)
    assert not np.allclose(v,r30[1728])
    pd.DataFrame(rows).to_csv(OUT/'all_gates_comparison.csv',index=False)
    rr=next(r for r in rows if r['model']=='R34_forward_selected')
    r35=read(OUT/'results.json')
    # Make fallback identity explicit: never advertise this as a different forecast.
    for name in ['cell30_DYNAMIC_GATE_R35_EXPERIMENTAL.csv','cell30_DYNAMIC_GATE_R35_GUARDED.csv']:
        np.testing.assert_allclose(pd.read_csv(OUT/name).iloc[:,1:],r30[1728],rtol=1e-10,atol=1e-8)
    validation=dict(csv=str(path.name),sha256=sha(path),rows=289,target_columns=30,finite=True,nonnegative=True,
                    changed_from_R30=True,submission=False,
                    R35_final_predictions_fell_back_to_R30=True,
                    tests='7 passed: future-target mutation, model reload, cap, gradient, chronological selector safeguards')
    write(OUT/'delivery.json',validation)
    lines=['# Cell30 动态门控实验：R34 延续与 R35', '',
           '**结论：六种门控训练均完成，尚未得到同时超过 R30 的 MAE、RMSE 的方案。新 CSV 为研究候选，不替换现有最佳版本，不自动提交。**','',
           '## 可下载预测', '',
           f'- [{path.name}]({path.name})：真正的新动态融合预测。门控类型由已成熟历史窗口选择，正式时段选用 R34 非线性门控；没有用当前起点之后的标签挑专家。',
           '- R35_EXPERIMENTAL 与 R35_GUARDED 文件的正式预测均退回 R30；不要将它们当作新的有效候选重复提交。', '',
           '## 方法', '',
           '- R34：早期固定基准、11 个专家视图、历史风险权重/线性门控/固定非线性特征门控。',
           '- R35：R30 固定基准、18 个专家视图；新模型中位数与近似均值分开。测试全局、线性、非线性三种权重函数，L2=0.003，初始基准权重0.6，最大修正35%。参数在 R35 评分前固定。',
           '- 每个时刻、每个小区的权重依赖历史漂移、历史波动、日内时间、预测步位置、预测流量水平及专家分歧。这里的“截取”是软权重切换，不是读取真实答案后挑选最低误差专家。',
           '- 各起点仅使用此前完整结束的、互不重叠的289步标签窗口。五组固定小区交叉拟合，目的小区组不参与该组门控训练。最早区间无成熟标签，回退固定基准。',
           '- R35 使用归一化的平滑MAE和RMSE等权损失；若训练区间任一真实指标退步或优化未收敛，拒绝该组修正。最终自动选型还要求过去完整区间无双指标退步。', '',
           '## 历史评估', '',
           '相同三个非重叠验证区间（576、1008、1439）；以下为合并误差。改善率正数更好，负数更差。所有历史数据此前已被查看，旧专家与旧基准亦包含历史选型影响，因此不能解释为全链路独立测试。', '',
           '| 方法 | MAE | RMSE | 对R30 MAE改善% | 对R30 RMSE改善% | 对早期 MAE改善% | 对早期 RMSE改善% |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        keys=['MAE','RMSE','vs_R30_MAE_pct','vs_R30_RMSE_pct','vs_early_MAE_pct','vs_early_RMSE_pct']
        lines.append('| '+r['model']+' | '+' | '.join(f'{r[k]:.5f}' for k in keys)+' |')
    lines+=['','## 问题定位', '',
            '- R34 新导出的前向选型策略，相对早期基准 MAE 仅改善0.03774%、RMSE仅改善0.05149%。仍逊于R30，不能据此声称提升成功。',
            '- R35 非线性门控在1008起点前的训练区间，4/5组同时改善两项误差；到1008验证区间，MAE退步1.12006%，RMSE改善0.55607%。这说明训练区间收益没有稳定迁移到下一天。',
            '- 后续窗口与正式预测时，R35非线性门控各组拟合结果仍是RMSE改善而MAE变差，保护逻辑全部拒绝。所有优化器均正常收敛，回退不是程序报错。',
            '- 专家整体上移可减少峰值平方误差，却增加更多普通时刻的绝对误差。当前短历史不足以可靠识别未来何时应该上移；扩大门控容量并未解决这个问题。',
            '- 当前有证据支持继续保留R30；若继续研究，优先采用按日期留出的约束风险训练、限制正向修正的门控，先证明双指标收益能跨日迁移，再增加容量。', '',
            '## 文件与复现', '',
            '- all_gates_comparison.csv：R34/R35全部五项指标、相对两套基准改善率。',
            '- comparison.csv、per_fold.csv：R35五指标与逐区间结果。',
            '- global/、linear/、nonlinear/：每个起点权重、训练标签范围、拒绝原因和预测。',
            '- plan.json：R35评分前登记参数；results.json：前向选型记录。',
            '- 在 portal_routes_20261031 运行 `py -3.13 round34_gates.py`，然后 `py -3.13 round35_dynamic.py`、`py -3.13 round35_report.py`。',
            '- 验证：`py -3.13 -m unittest test_round35_dynamic test_round34_selection`，7项通过；包括未来标签扰动不影响预测、已保存权重重载一致、梯度数值核对、幅度约束。',
            '- 新专家预测已由5090完成；门控数据规模小，本轮训练和评分在本机CPU完成，未重复调用GPU。','']
    (OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    print('EXPORTED',path);print('SELECTED_METRICS',rr)


if __name__=='__main__':main()
