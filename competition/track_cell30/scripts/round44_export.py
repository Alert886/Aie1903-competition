"""Export an exact-R36-anchored, bounded weekend adaptation for manual scoring."""
from pathlib import Path
import numpy as np
import pandas as pd
from round33_protocol import ROOT,H,METRICS,metrics,write,read,sha
from round36_robust import inputs,basis,OUT as R36

OUT=ROOT.parent/'round44_cell30_R36_weekend_20261104'
SEEDS=(42,1903,2026)

def apply_adapter(base,equal,weekend,dates,force_weekend=False):
    dates=pd.DatetimeIndex(dates)
    assert base.shape==equal.shape==weekend.shape==(len(dates),30)
    for a in (base,equal,weekend):assert np.isfinite(a).all() and (a>=0).all()
    enabled=np.ones(len(dates),bool) if force_weekend else np.asarray(dates.dayofweek>=5)
    delta=.25*np.clip(weekend-equal,-.2*base,.2*base)
    p=base+enabled[:,None]*delta
    assert np.isfinite(p).all() and (p>=0).all()
    np.testing.assert_array_equal(p[~enabled],base[~enabled])
    assert np.max(abs(p-base)/np.maximum(base,1e-12))<=.05000001
    return p

def main():
    assert not (OUT/'delivery.json').exists(),'Preserve the completed experiment; do not overwrite its submission CSV.'
    _,base,experts=inputs();anchors={};replays=[]
    for o in (1439,1728):
        d=basis(base[o],experts[o],'flow_worst_day');p=base[o].copy()
        for group in read(R36/f'flow_worst_day/model_{o}.json')['groups']:
            cells=group['excluded_cells'];p[:,cells]+=1e6*(d[:,cells]@np.array(group['model']['weights']))
        original=np.load(R36/f'flow_worst_day/prediction_{o}.npy')
        np.testing.assert_array_equal(p,original);anchors[o]=original
        replays.append(dict(origin=o,exact_equal=True,prediction_sha256=sha(R36/f'flow_worst_day/prediction_{o}.npy')))
    original_csv=R36/'cell30_R36_flow_worst_day_RESEARCH.csv'
    old_frame=pd.read_csv(original_csv)
    np.testing.assert_allclose(old_frame.iloc[:,1:].to_numpy(float),anchors[1728],rtol=1e-12,atol=1e-8)
    train=pd.read_csv(ROOT/'data/cell30/cell_30_train.csv');y=train.iloc[:,1:].to_numpy(float)
    template=pd.read_csv(ROOT/'data/cell30/cell_30_test.csv')
    dates=pd.date_range(pd.to_datetime(train.iloc[0,0]),periods=1728+H,freq='5min')
    preds={};records=[];members={}
    for o in (1439,1728):
        for mode in ('equal','weekend'):
            ms=[]
            for seed in SEEDS:
                path=OUT/f'gpu/runs/{o}/s{seed}/{mode}';m=read(path/'complete.json')
                assert m['last_training_label']<o and m['reload_equal'] and m['future_mutation_equal'] and m['frozen_encoder_equal']
                ms.append(np.load(path/'prediction.npy'));records.append(m)
            preds[o,mode]=np.mean(ms,axis=0);members[o,mode]=np.stack(ms)
    future=dates[1728:];p=apply_adapter(anchors[1728],preds[1728,'equal'],preds[1728,'weekend'],future)
    assert np.sum(future.dayofweek>=5)==287 and (future[:2].dayofweek<5).all()
    np.testing.assert_array_equal(p[:2],anchors[1728][:2])
    frame=pd.DataFrame(p,columns=template.columns[1:]);frame.insert(0,template.columns[0],template.iloc[:,0])
    filename='cell30_R44_R36_WEEKEND_ADAPTED.csv';target=OUT/filename
    frame.to_csv(target,index=False,float_format='%.10f');again=pd.read_csv(target)
    assert again.shape==(289,31) and list(again)==list(template) and again.iloc[:,0].equals(template.iloc[:,0])
    np.testing.assert_allclose(again.iloc[:,1:].to_numpy(float),p,rtol=1e-12,atol=1e-8)
    np.save(OUT/'final_prediction.npy',p)
    # The last observed day is Friday: ordinary deployment remains R36 exactly.
    o=1439;normal=apply_adapter(anchors[o],preds[o,'equal'],preds[o,'weekend'],dates[o:o+H])
    stress=apply_adapter(anchors[o],preds[o,'equal'],preds[o,'weekend'],dates[o:o+H],True)
    np.testing.assert_array_equal(normal,anchors[o])
    rows=[dict(method=name,**dict(zip(METRICS,metrics(y[o:o+H],v)))) for name,v in
        [('R36_Friday',anchors[o]),('ordinary_Friday_deployment',normal),('forced_weekend_on_Friday_STRESS_ONLY',stress),
         ('LSTM_equal',preds[o,'equal']),('LSTM_weekend_weighted',preds[o,'weekend'])]]
    pd.DataFrame(rows).to_csv(OUT/'friday_stress_ONLY.csv',index=False)
    delta=p-anchors[1728];relative=delta/np.maximum(anchors[1728],1e-8)
    by_hour=pd.DataFrame(dict(timestamp=template.iloc[:,0],mean_R36=anchors[1728].mean(1),mean_new=p.mean(1),mean_delta=delta.mean(1)))
    by_hour.to_csv(OUT/'forecast_changes.csv',index=False)
    seed_delta=members[1728,'weekend']-members[1728,'equal']
    agreement=((seed_delta>=0).all(0)|(seed_delta<=0).all(0))
    old_official=dict(MAE=430236.7161,RMSE=865266.4184,MAPE=37.6731,MAPE_ge_300000=31.4132,MAPE_ge_1000000=26.1280)
    delivery=dict(file=filename,sha256=sha(target),rows=289,target_columns=30,
        baseline_file=str(original_csv),baseline_sha256=sha(original_csv),r36_replays=replays,
        friday_first_two_unchanged=True,weekend_target_rows=287,all_finite_nonnegative=True,csv_replay_equal=True,
        max_absolute_change=float(abs(delta).max()),mean_absolute_change=float(abs(delta).mean()),
        max_relative_change=float(abs(relative).max()),seed_direction_agree_points=int(agreement[2:].sum()),weekend_points=287*30,
        previous_official_R36=old_official,new_official_scores=None,automatic_submission=False,
        fidelity='Exact R36 original cached ensemble plus newly retrained paired LSTM difference adapter. Pretrained foundation experts and R36 gate are not retrained.',
        sunday_used_for_training=True,independent_weekend_validation=False,hyperparameters_changed_after_stress=False)
    write(OUT/'training_summary.json',dict(records=records,base_runs=6,adapted_heads=12,seeds=list(SEEDS)))
    write(OUT/'delivery.json',delivery)
    selected=[r for r in records if r['origin']==1728]
    masses={m:next(r['weekend_sampling_mass'] for r in selected if r['mode']==m) for m in ('equal','weekend')}
    md='''# Cell30 R44：基于官网原版 R36 的周末适配重训

## 本次可提交文件

`cell30_R44_R36_WEEKEND_ADAPTED.csv`，289行、30个小区目标列，时间与官方模板一致；全部有限、非负。用户手动提交，本程序未访问提交接口。

本轮按用户澄清，目标是利用周日与未来周六可能共享的模式调整训练，不再追逐周日评分阈值。基座为官网提交过的 R36 `flow_worst_day`，不是 R41 的结构近似版，也不是 R43 的周日调参配方。

## 训练方案与执行

1. 用原R30基座、原12个专家预测和R36保存的门控系数，逐点还原1439、1728两个起点，结果与原R36缓存完全相同；最终缓存与原CSV也核对一致。
2. 随机种子42、1903、2026。每个种子从随机权重训练原32单元共享LSTM，2,000步，以工作日作为目标标签，历史输入可包含当时已知的周日观测。预测范围和48点输入结构不变。
3. 每个基模型复制为两个分支：日期等权对照、周末标签权重4且工作日权重1。两分支各训练500步，只更新预测头，冻结LSTM编码器与小区嵌入，加入对基模型预测头参数的回拉正则。归一化固定为同一工作日均值，避免把归一化变化误认成周末学习收益。
4. 不引入训练时无法辨识的周末二值输入；使用独立分支表达周末适配。只有目标时间为周六/周日时才启用该分支。
5. R36的外部专家和门控系数保持原样，追加三种子平均后的差分修正：

`新预测 = R36 + 0.25 × clip(周末加权LSTM − 等权LSTM, −0.2×R36, 0.2×R36)`

等权与加权分支使用相同初始化、训练步数及随机种子。使用差值是为了尽量分离“强调周末”的变化，而非直接把绝对精度较弱的LSTM混入R36。单点最大改动为R36的0.05倍；前两个周五时刻保持R36原值。

这是**R36主干上的新周末适配层重训**，不是声称全部Chronos、TimesFM、Toto等预训练专家都重新训练过。

## 数据与验证边界

只有一个完整周日，首个周六只有两行，因此不存在可独立检验新方案的完整已知周六。周日现已作为训练样本，不能再把训练后的周日误差称作独立验证成绩。

48点输入后只有242个周日目标时刻可用于训练，凌晨部分和最长跨日跨度仍依赖工作日基础模型；没有补造跨午夜周日标签。与R40的强烈周末采样不同，本次采用较温和加权、冻结编码器、参数回拉和最终幅度限制。

另在1439起点训练了严格前缀模型，检查最后一个工作日。正常部署模式在周五不启用适配，因此与R36完全一致；额外强制开启周末分支的结果仅用于压力诊断，见 `friday_stress_ONLY.csv`。没有根据压力测试重新挑权重，也没有把它当成周末验证。

## 验证结果

- 六个基础训练、十二个微调预测头均完成；所有分支权重重载预测一致。
- 修改预测起点之后的原数据，训练特征与预测保持一致；微调后编码器及嵌入与各自基模型完全相同。
- 原R36完整门控重放、CSV行列与时间、非负有限值、最大修正幅度、前两个周五点不变均通过检查。
'''
    md+=f"\n最终训练采样中周末标签概率质量：等权分支 {masses['equal']:.6f}，周末加权分支 {masses['weekend']:.6f}。新CSV相对R36平均绝对改动 {delivery['mean_absolute_change']:.4f}，最大绝对改动 {delivery['max_absolute_change']:.4f}。这描述预测变化，不代表误差改善。\n"
    md+='''
## 官网成绩

原R36：MAE 430236.7161、RMSE 865266.4184、MAPE 37.6731、Masked ≥30万 31.4132、Masked ≥100万 26.1280。

新版本尚未提交，成绩未知。保留原R36，不自动将新候选设为最终版本。

## 复现文件

- `plan.json`：执行前固定的设计与边界。
- `gpu/runs/`：基础模型及两个适配分支的权重、曲线、预测、验证记录。
- `training_summary.json`、`delivery.json`：运行及导出记录。
- `forecast_changes.csv`：相对R36的逐时刻变化；`friday_stress_ONLY.csv`：非周末压力测试。
- 代码位于 `../portal_routes_20261031/round44_weekend_worker.py`、`round44_export.py`、`test_round44_weekend.py`。GPU环境沿用R41记录的PyTorch 2.11.0+cu130。
'''
    (OUT/'README.md').write_text(md,encoding='utf-8')
    for file in ('round44_weekend_worker.py','round44_plan.py','round44_export.py','test_round44_weekend.py'):
        (OUT/file).write_bytes((ROOT/file).read_bytes())
    print(pd.DataFrame(rows).to_string(index=False));print('DELIVERED',target)
    print('CHANGES',delivery['mean_absolute_change'],delivery['max_absolute_change'],delivery['max_relative_change'])

if __name__=='__main__':main()
