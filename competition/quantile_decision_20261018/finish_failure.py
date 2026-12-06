"""Independent DEV-only audit and documentation of an empty quantile freeze."""
from pathlib import Path
import csv,sys
sys.dont_write_bytecode=True
import numpy as np
import decision as q
def metric_vector(y,p):
    a=abs(p-y);pct=100*a/y
    return np.array([a.mean(),np.sqrt(np.mean((p-y)**2)),pct.mean(),pct[y>=300000].mean(),pct[y>=1000000].mean()])
def main():
    frozen=q.frozen();assert not frozen['selected'];assert not (q.ROOT/'runs/confirmation.json').exists()
    dev=q.read(q.ROOT/'runs/development.json');data=q.c.Data();checks=[]
    for row in dev['candidates']+dev['controls']:
        ratios={'target':[],'published':[]};maxerror=0.
        for o in q.c.DEV:
            entry=row['predictions'][str(o)];path=q.PROJECT/entry['path'];assert q.c.sha(path)==entry['sha256']
            p=np.load(path,allow_pickle=False);rebuilt=q.predict(row,o);maxerror=max(maxerror,float(abs(p-rebuilt).max()));assert np.allclose(p,rebuilt,rtol=1e-12,atol=1e-7)
            y=data.values[o:o+289];own=metric_vector(y,p);assert np.allclose(own,[q.c.metrics(y,p)[k] for k in q.c.METRICS],rtol=1e-12,atol=1e-10)
            for ref,base in [('target',q.c.BASE),('published',q.G)]:
                r=own/metric_vector(y,q.shared.array(base,o));ratios[ref].append(r);saved=next(x['ratios'] for x in row[ref]['folds'] if x['origin']==o);assert np.allclose(r,saved,rtol=0,atol=2e-13)
        for ref in ratios:
            r=np.array(ratios[ref]);assert abs(100*(1-r.mean())-row[ref]['mean_gain_percent'])<1e-10
            assert int((r.mean(0)<1-q.TOL).sum())==row[ref]['metric_wins']
        checks.append(dict(name=row['name'],valid=row['valid'],minimum_constraint_slack=row['minimum_slack'],max_float64_rebuild_error=maxerror,metric_recomputed=True))
    q.write(q.ROOT/'runs/independent_audit.json',dict(passed=True,DEV_only=True,CONF_read=False,selected=[],all18_DEV_recomputed=checks,
        source_sha256={p.relative_to(q.PROJECT).as_posix():q.c.sha(p) for p in [Path(__file__),*q.sources()]},protocol_sha256=q.c.sha(q.ROOT/'protocol.json'),frozen_sha256=q.c.sha(q.ROOT/'runs/frozen.json'),development_sha256=q.c.sha(q.ROOT/'runs/development.json'),
        future_isolation='Only fixed native forecast arrays enter directions. No future label parameter. Data labels are used only in DEV fitting and scoring. Upstream prefixmutation flag/array/protocol hashes checked, no newGPU inference.'))
    columns=['name','valid','eligible_for_freeze','target_mean_gain_percent','published_mean_gain_percent','published_metric_wins','published_fold_wins','published_worst_single_deterioration_percent','coefficients']
    with (q.ROOT/'runs/development_summary.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(columns)
        for r in dev['candidates']+dev['controls']:w.writerow([r['name'],r['valid'],r['eligible_for_freeze'],r['target']['mean_gain_percent'],r['published']['mean_gain_percent'],r['published']['metric_wins'],r['published']['fold_wins'],r['published']['worst_single_deterioration_percent'],str(r['coefficients'])])
    lines=['# Toto 原生分位数决策：DEV 未通过','',
        '本轮 12 组配方相对已发布融合方案仅有 2 或 3 项平均指标实际改善，未达到至少四项要求；6 个纯校准对照均未满足约束。冻结集合为空，未读取本轮 CONF、未生成新最终 CSV、未修改默认候选。','',
        '不同评价损失可能对应不同的最佳点预测，这是本实验的动机。[Gneiting: Making and Evaluating Point Forecasts](https://arxiv.org/abs/0912.0902) 讨论预测目标与评分函数的匹配。本实现是有限样本五指标约束拟合，没有解析 Bayes 最优保证，也不是贝叶斯方法复现。另一篇建议文献 [Quantiles as optimal point forecasts](https://www.sciencedirect.com/science/article/pii/S0169207010000063) 的出版社页面返回 403，未据未读取的正文作结论。','',
        '明确区分参考：original target 为 accuracy_seed_next/runs/objective_blend/equal_average；published 为 foundation_gate_20261018/runs/final/load1000000_all_exclude_M6。DEV 720/864/1008；CONF 576/1152/1439。所有历史窗口此前已反复曝光且重叠，本轮是在旧门控复验和纯增量迁移之后登记的探索，不是盲测。','',
        '固定输入仅为 Toto raw_joint_c576 的 q0.3、q0.5、q0.7。b 是 original target 预测，g=b/(b+1000000)。shared 对各分位使用 dτ=g*(qτ-b)；partitioned 分别用 d0.3=g*(1-g)*(q0.3-b)、d0.5=g*(q0.5-b)、d0.7=g²*(q0.7-b)。p=(1+cal)*b+Σwτ*dτ。未根据本轮 CONF 更换分位点或门控。','',
        '权重非负且和≤0.6，cal∈[-0.01,0.01]，保证预测≥0.39*b。正则为 0.01*((Σw)²+w0.3²+w0.7²+cal²)；两个旁侧分位权重为零时，与原中位数配方的正则精确相同，避免复制专家造成正则人为减小。初值采用已发布配方完整精度 [0,0.5434514105979565,0,0.003213100078256729]。','',
        '2 种结构 × 6 保护集合（五项全保护或五个四项子集）=12 拟合，另加 6 校准对照。目标为 original target 的五指标误差比值均值；逐 DEV 折每指标相对两参考均不可退步超过 2%；受保护均值相对 published 不可退步。浮点容差统一为比值 1e-8。筛选还必须相对两参考都至少四项实际改善、多数区间改善及整体下降。','',
        '| 配方 | 相对 target 平均下降% | 相对 published 平均下降% | published 实际改善项数 | 合格 |','|---|---:|---:|---:|---|']
    for r in dev['candidates']:lines.append(f"| {r['name']} | {r['target']['mean_gain_percent']:.9f} | {r['published']['mean_gain_percent']:.9f} | {r['published']['metric_wins']}/5 | 否 |")
    lines+=['',
        '最佳平均 DEV 配方为 shared_exclude_RMSE（partitioned 同配方退化成相同预测）：相对 published 平均下降 0.087611%，但仅 MAE、MAPE、M3 三项改善，M6 恰好不变，RMSE 退步约 0.138077%。不能把不退步算成实际改善，也不能把边界上的数值误差算成第四项。','',
        '保护全部五项时，shared 配方对 MAE/MAPE/M3 的平均改善约 0.028469%/0.122883%/0.041529%，RMSE 和 M6 在零收益边界；同样只有三项。q0.3 的权重均接近零，部分配方使用少量 q0.7，但仍未消除冲突。纯校准对照返回不可行，状态和约束缺口原样保存，不作为可用方案。','',
        '先看 protocol.json、runs/development_summary.csv、runs/frozen.json 和 runs/independent_audit.json。验证已覆盖解析指标/正则梯度、规范五指标一致、仅中位数时预测和正则恢复已发布方案、非负下界、18 组 DEV 保存结果独立重算。预测特征无真值参数；前缀变动检查复用哈希绑定的 Toto 上游记录，没有新增 GPU 推理。','',
        '在 competition 目录运行 `python quantile_decision_20261018/finish_failure.py` 可重做 DEV 审计与报告。依赖版本在 environment.json；decision.py 复用只读 branch_transfer/branch.py 的通用评分函数，协议绑定该源码哈希。原实验已冻结，不能在原目录再次搜索或覆盖。没有确认候选，因此不提供误导性的正式 CSV。默认发布和比赛提交均未改变。','']
    (q.ROOT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    q.write(q.ROOT/'delivery_summary.json',dict(status='DEV_failed_no_candidate',selected=[],CONF_read=False,published_default_changed=False,
        best_candidate_DEV_published_gain_percent=max(r['published']['mean_gain_percent'] for r in dev['candidates']),maximum_actual_mean_metric_wins=max(r['published']['metric_wins'] for r in dev['candidates']),
        reason='No candidate improves four published-reference metric means. Boundary ties are not counted as wins. Six calibrationcontrols infeasible.',protocol_sha256=q.c.sha(q.ROOT/'protocol.json'),frozen_sha256=q.c.sha(q.ROOT/'runs/frozen.json'),audit_sha256=q.c.sha(q.ROOT/'runs/independent_audit.json'),post_confirmation_exploration=True,independent_blind_validation=False))
    files={}
    for p in sorted(q.ROOT.rglob('*')):
        if not p.is_file() or p.name=='manifest.json' or any(x=='__pycache__' or x.startswith('.!!!') for x in p.parts):continue
        files[p.relative_to(q.ROOT).as_posix()]=dict(sha256=q.c.sha(p),bytes=p.stat().st_size)
    q.write(q.ROOT/'manifest.json',dict(files=files,selected=[],CONF_read=False,published_default_changed=False))
    print('FAILURE_AUDIT_PASS',len(checks),'fits; manifest',q.c.sha(q.ROOT/'manifest.json'),flush=True)
if __name__=='__main__':main()
