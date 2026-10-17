"""Audit an empty DEV freeze and retain failure evidence without reading CONF."""
from pathlib import Path
import csv,sys
sys.dont_write_bytecode=True
import numpy as np
from scipy.optimize import linprog
import branch as b
def metric_vector(y,p):
    a=abs(p-y);percent=100*a/y
    return np.array([a.mean(),np.sqrt(np.mean((p-y)**2)),percent.mean(),percent[y>=300000].mean(),percent[y>=1000000].mean()])
def main():
    frozen=b.frozen();assert not frozen['selected'];assert not (b.ROOT/'runs/confirmation.json').exists()
    dev=b.read(b.ROOT/'runs/development.json');data=b.c.Data();checks=[];direction_rows=[]
    for row in dev['candidates']+dev['controls']:
        assert np.array_equal(row['coefficients'],np.zeros(len(row['coefficients'])))
        maxerror=0.
        for o in b.c.DEV:
            entry=row['predictions'][str(o)];path=b.PROJECT/entry['path'];assert b.c.sha(path)==entry['sha256']
            p=np.load(path,allow_pickle=False);rebuilt=b.predict(row,o);maxerror=max(maxerror,float(abs(p-rebuilt).max()))
            assert np.allclose(p,rebuilt,rtol=1e-12,atol=1e-7)
            y=data.values[o:o+289];own=metric_vector(y,p)
            assert np.allclose(own,[b.c.metrics(y,p)[k] for k in b.c.METRICS],rtol=1e-12,atol=1e-10)
            for ref,base in [('target',b.c.BASE),('published',b.G)]:
                r=own/metric_vector(y,b.array(base,o));saved=next(x['ratios'] for x in row[ref]['folds'] if x['origin']==o)
                assert np.allclose(r,saved,rtol=0,atol=2e-13)
        checks.append(dict(name=row['name'],zero_coefficients=True,max_float64_rebuild_error=maxerror))
    for structure in b.STRUCTURES:
        score=b.Score(structure);v,grad=score.calc(np.zeros(2));gp=grad['published'].mean(0);go=grad['target'].mean((0,1));tangent=[]
        for excluded in b.EXCLUDES:
            protected=[j for j in range(5) if j!=excluded]
            # Diagnostic only: infinitesimal alpha=epsilon and cal=t*epsilon.
            # Average protected published metrics require gp[:,0]+t*gp[:,1]<=0.
            result=linprog([go[1]],A_ub=gp[protected,1:2],b_ub=-gp[protected,0],bounds=[(None,None)],method='highs')
            tangent.append(dict(excluded=None if excluded is None else b.c.METRICS[excluded],linearized_nonzero_direction_feasible=bool(result.success),
                best_cal_per_alpha=float(result.x[0]) if result.success else None,
                best_target_ratio_derivative=float(go[0]+result.fun) if result.success else None,
                diagnostic_not_an_additional_fit=True))
        direction_rows.append(dict(structure=structure,published_mean_ratio_derivative_per_alpha=dict(zip(b.c.METRICS,gp[:,0].tolist())),
            published_mean_ratio_derivative_per_cal=dict(zip(b.c.METRICS,gp[:,1].tolist())),target_objective_derivative=go.tolist(),tangent_constraints=tangent))
    b.write(b.ROOT/'runs/independent_audit.json',dict(passed=True,DEV_only=True,CONF_read=False,no_qualifying_candidate=True,
        all18_DEV_recomputed=checks,source_sha256={p.relative_to(b.PROJECT).as_posix():b.c.sha(p) for p in [Path(__file__),*b.source_files()]},
        protocol_sha256=b.c.sha(b.ROOT/'protocol.json'),frozen_sha256=b.c.sha(b.ROOT/'runs/frozen.json'),development_sha256=b.c.sha(b.ROOT/'runs/development.json')))
    b.write(b.ROOT/'runs/direction_diagnostics.json',dict(DEV_only=True,CONF_read=False,not_new_selection=True,rows=direction_rows,
        interpretation='At zero, the transferred pure delta improves only M3 on average against publishedg; MAE/RMSE/MAPE/M6 derivatives worsen. Calibration can compensate some but protected4or5 constraints prevent an objective-improving infinitesimal feasible change. Tangent LP is explanatory only, no new prediction/weight chosen.'))
    with (b.ROOT/'runs/development_summary.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['name','alpha','calibration','target_mean_gain_percent','published_mean_gain_percent','published_metric_wins','eligible_for_freeze'])
        for r in dev['candidates']+dev['controls']:w.writerow([r['name'],0,0,r['target']['mean_gain_percent'],r['published']['mean_gain_percent'],r['published']['metric_wins'],r['eligible_for_freeze']])
    text='''# 纯 LSTM 改进增量迁移：DEV 未通过

预登记 12 个增量配方和 6 个匹配纯校准对照全部选择 alpha=0、cal=0，即保留已发布融合预测。冻结集合为空，因此没有读取本轮纯模型 CONF、新生成最终候选或比赛提交。默认方案不变。

目的：纯 LSTM 内部改进是否也能改善当前混合方案。纯分支先独立在 DEV 冻结首候选 head09_alpha0p25，随后本实验才接入它；没有用基础模型输出训练或选择纯 LSTM。

old 为 lstm_accuracy_next/runs/final/ensemble/equal_average；new 为 0.75*old+0.25*lstm_shapelevel_next/runs/final/candidate0/equal_average；g 为已发布 foundation_gate/load1000000_all_exclude_M6；原目标 baseline 为 accuracy_seed_next/objective_blend/equal_average。

两个固定修正：additive d=clip(new-old,-0.5*g,0.5*g)；relative d=clip(g*(new-old)/(old+1),-0.5*g,0.5*g)。预测 p=g*(1+cal)+alpha*d，alpha∈[0,1]，cal∈[-0.005,0.005]，保证 p≥0.495*g≥0。所有输入仅为已冻结预测，不按未来真流量分流。

矩阵为 2 种修正 × 6 个保护集合（全部五项，或任选四项），另加 6 个校准对照。目标是原 baseline 五项误差比值均值加 0.001*alpha²+0.01*cal²。每 DEV 折每指标相对原 baseline 和 g 都不能退步超过 2%；受保护指标相对 g 的均值不能退步。统一使用 1e-8 比值容差。候选还须对两参考都至少四项实际均值改善、多数区间改善、综合下降；优先对 g 五项改善。

直觉解释：纯模型的错误和混合方案的错误不同。对纯模型有利的改动可能已经被混合方案其他成员补偿过。这里零点的增量导数只改善 M3，其余四项方向均恶化；校准又需要同时兼顾这些指标，预定保护约束下找不到更好的非零方案。runs/direction_diagnostics.json 中的局部线性诊断只解释失败，没有据此新增拟合或选型。

先看 protocol.json、runs/development_summary.csv、runs/frozen.json、runs/independent_audit.json。已核对新纯缓存与固定 .75/.25 组合精确相同；new==old 时修正为零；clip 非负边界；解析梯度与规范五指标一致；18 组 DEV 保存数组独立重算通过。DEV 为 720/864/1008；CONF 为 576/1152/1439，本分支未读取本轮 CONF 预测。

这是历史反复探索，旧窗口此前已曝光且重叠，不是盲测。此处只检查纯模型内部增量迁移，不应解释为纯模型训练引用了外部模型。没有新增训练或 GPU 消耗，也没有重新检验上游采样/随机种子稳定性。

在 competition 目录运行 `python branch_transfer_20261018/finish_failure.py` 可重做只读 DEV 审计和报告生成（依赖 environment.json）。branch.py 提供 register/verify/search/freeze/confirm；原实验已冻结，禁止原地重新搜索。confirm 还要求根代理明确释放记录，此次空冻结不执行确认。重做研究请另建目录登记，旧源码、配方和预测保留。
'''
    (b.ROOT/'README.md').write_text(text,encoding='utf-8')
    b.write(b.ROOT/'delivery_summary.json',dict(status='DEV_failed_no_candidate',selected=[],CONF_read=False,published_default_changed=False,
        reason='All12transfer and6calibrationcontrol fits retained zerochange. Pure improvement did not transfer under both-reference guards.',
        protocol_sha256=b.c.sha(b.ROOT/'protocol.json'),frozen_sha256=b.c.sha(b.ROOT/'runs/frozen.json'),audit_sha256=b.c.sha(b.ROOT/'runs/independent_audit.json'),post_confirmation_exploration=True,independent_blind_validation=False))
    files={}
    for p in sorted(b.ROOT.rglob('*')):
        if not p.is_file() or p.name=='manifest.json' or any(x=='__pycache__' or x.startswith('.!!!') for x in p.parts):continue
        files[p.relative_to(b.ROOT).as_posix()]=dict(sha256=b.c.sha(p),bytes=p.stat().st_size)
    b.write(b.ROOT/'manifest.json',dict(files=files,selected=[],CONF_read=False,published_default_changed=False))
    print('FAILURE_AUDIT_PASS',len(checks),'fits; manifest',b.c.sha(b.ROOT/'manifest.json'),flush=True)
if __name__=='__main__':main()
