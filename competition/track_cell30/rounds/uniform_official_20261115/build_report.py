"""Recompute every reported score from saved predictions, then write the round record."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
import scipy
from cdf_joint import EVAL,H,score
P=Path(__file__).resolve().parent
STEMS=['cdf','conflict','guarded_conflict','guarded_day','grid_day','day_robust','pareto_projection','peak_protected']


def main():
    y=pd.read_csv(P/'inputs/weekday.csv').iloc[:,1:].to_numpy(float)
    bank=dict(np.load(P/'inputs/parent_native.npz'))
    yy=np.concatenate([y[o-290:o-290+H] for o in EVAL]);bb=np.concatenate([bank[f'latest_{o}'] for o in EVAL]);base=score(yy,bb)
    rows=[]
    for stem in STEMS:
        meta=json.loads((P/f'{stem}_results.json').read_text())
        saved=np.load(P/f'{stem}_predictions.npz')
        for arm in meta['candidates']:
            ps=np.concatenate([saved[f'{arm}_{o}'] for o in EVAL]).astype(float)
            vals=score(yy,ps);gains=100*(1-vals/base)
            windows={}
            for o in EVAL:
                yt=y[o-290:o-290+H];p=saved[f'{arm}_{o}'];b=bank[f'latest_{o}']
                windows[str(o)]={'metrics':score(yt,p).tolist(),'gain_pct':(100*(1-score(yt,p)/score(yt,b))).tolist()}
            rows.append({'id':f'{stem}/{arm}','metrics':vals.tolist(),'gain_pct':gains.tolist(),'windows':windows,
                         'all_five_pooled_positive':bool(np.all(gains>1e-6)),
                         'formal_forecast_changed':bool(np.max(abs(saved[f'{arm}_1728']-bank['latest_1728']))>1e-6)})
    qualified=[r['id'] for r in rows if r['all_five_pooled_positive']]
    boards=json.loads((P/'cell30_public_leaderboards.json').read_text())
    keys=['mae','rmse','mape','masked_mape_3e5','masked_mape_1e6']
    best=np.array([next(a['value'] for a in boards['boards'][k]['rows'] if a['team']=='XMTech') for k in keys])
    refs=json.loads((P/'inputs/official_reference.json').read_text());official_base=np.array(refs['scores']['Substantial'])
    result={'status':'no_qualified_candidate' if not qualified else 'needs_full_candidate_acceptance',
            'exact_parent':'Substantial','canonical_float64_pooled_parent_metrics':base.tolist(),
            'current_team_best_per_metric':best.tolist(),'required_gain_from_official_parent_to_equal_each_record_pct':(100*(1-best/official_base)).tolist(),
            'metric_order':['MAE','RMSE','MAPE','MAPE_ge_300k','MAPE_ge_1m'],'variants_tested':len(rows),
            'positive_means':'error reduction; negative means regression','candidates':rows,'pooled_passers':qualified,
            'csv_exported':False,'official_attempts_used_by_this_round':0,
            'remaining_cell30_attempts_observed':1,
            'local_runtime':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__}}
    (P/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    lines=[
      'Cell30 均衡优化研究记录 · 2026-11-15',
      '',
      f'本轮完成 {len(rows)} 个固定或有限对照版本。没有版本通过五项汇总误差同时下降的第一道门槛；因此没有生成新提交 CSV，也没有使用官网次数。收益有限的组件保留在预测缓存中，不能把它们称为通过验收的成品。',
      '',
      '所有数字以误差下降为正。历史对照统一使用 Substantial 同一个基座，在 861、1150、1439 三个不重叠目标窗口上重新计算 float64 指标；正式起点 1728 的父预测逐点等于曾提交的 Substantial CSV。不会只在正式输出处换成 Second Guarded 或 Clean7。旧窗口已经被反复研究，下面是探索性证据，不是新盲测。',
      '',
      '**官网证据已更新。** 当前队伍逐指标记录如下，它们来自不同提交，不能拼成一个真实提交的五项成绩。',
      '',
      '| 指标 | 队伍最佳 | 排名 | 来源 |',
      '|---|---:|---:|---|']
    sources=['Clean7','R65 weekend','MAPE/300k Hunter','MAPE/300k Hunter','1m Hunter（新提交）']
    for name,k,source in zip(result['metric_order'],keys,sources):
        r=next(a for a in boards['boards'][k]['rows'] if a['team']=='XMTech')
        lines.append(f'| {name} | {r["value"]:.4f} | {r["rank"]} | {source} |')
    lines += [
      '',
      '00:16:13 的 `cell30_RANK1_HUNTER_MASKED1M_20261114.csv` 全部官网成绩为 **613391.2089 / 943166.5360 / 152.8972 / 48.3508 / 23.0055**。它把 ≥100万 MAPE 刷到第一，但其他四项显著变差，不能作为“均衡成功”的证据。已登录官网 `/submit` 显示 Cell30 剩余 1 次；本轮仅阅读。完整八条近期提交及来源在 `official_feedback.json`，公开榜单在 `cell30_public_leaderboards.json`。',
      '',
      '用户提供的两份 Grid273 新成绩也已归档。相对同一个 GPU1 父提交，BALANCED_NATIVE 的五项变化为 **−0.0501%、−0.0194%、+0.5481%、+0.2775%、+0.1236%**；MASKED100K 的变化为 **−0.1674%、−1.1734%、+43.9207%、−26.9504%、+9.1114%**。专项确实成功，但均衡版 MAE/RMSE 并未改善。此前由历史增益等比例推算官网的点估计不能当成保证，误差保存在 `grid_transfer_error.json`。',
      '',
      '**完整实验结果：百分比，正数表示改善。**',
      '',
      '| 实验 / 版本 | MAE | RMSE | MAPE | ≥30万 | ≥100万 |',
      '|---|---:|---:|---:|---:|---:|']
    for r in rows:lines.append('| '+r['id']+' | '+' | '.join(f'{v:+.4f}%' for v in r['gain_pct'])+' |')
    lines += [
      '',
      'guarded 三组的 0 不是收益：历史验证没有通过，代码返回了逐点相同的父预测。`day_robust/worst_day` 在最后的正式起点也选择零修正。没有将“没有退步”等同于“完成提升”。',
      '',
      '**为什么失败：损失最优解本来就不同。** 给定条件分布，MAE 的最优值是中位数，MSE/RMSE 的最优值是均值，MAPE 是按 1/y 加权的中位数；掩码 MAPE 进一步只保留 y≥T 的质量：',
      '',
      r'\[L_T(p)=\frac{100}{P(Y\ge T)}E[1_{Y\ge T}|p-Y|/Y].\]',
      '',
      '因此，单独优化 ≥100万 会忽略真实流量不足100万的成本。`group_mask1m` 的 ≥100万 改善 2.3311%，但普通 MAPE 退步 2.8642%、≥30万退步1.5193%。它在100万—300万区间减少绝对误差，却在30万—100万区间增加绝对误差；真实流量分段只用于事后诊断，未用于预测门控。普通均值方向的 RMSE 改善0.6999%，同时 MAPE 退步3.8433%，也是这类取舍。',
      '',
      'nominal_joint、global_joint、group_joint 分别检验原始概率质量、历史全局校准、按预测流量分组的收缩校准。对应表格显示没有一种能消除冲突；group_median 向中位数移动同样牺牲相对误差。prequential_fair 只用已发生目标拟合六种动作的共享权重，仍在后续窗口丢失 MAPE/≥30万 收益。不是把损失加权之后就自动得到五项共同下降。',
      '',
      r'对固定方向 d，MAE 初始导数为 \(N^{-1}\sum_i\operatorname{sign}(p_i-y_i)d_i\)，RMSE 为 \(\sum_i(p_i-y_i)d_i/(N\,RMSE)\)，掩码 MAPE 为 \(100\sum_{y_i\ge T}\operatorname{sign}(p_i-y_i)d_i/(N_T y_i)\)。',
      '',
      'group_mean 与 group_mask1m 在三个窗口的普通 MAPE 导数均为正。由于这些评分损失对预测是凸的，沿同一条固定方向减小正权重，也无法让该窗口的 MAPE 变成严格改善。这只排除了该方向，不代表所有模型都无法进步。每个分布动作的逐窗导数与流量段贡献均保存在 `cdf_results.json`。',
      '',
      r'**为什么增加训练和门控也没有解决。** MGDA 选取五个训练损失梯度的最小范数凸组合，实测训练五项降低约2%–6%，但后续日回测仍退步。训练共同下降 \(\nabla L_{train,j}^T d<0\) 不意味着新一天也满足 \(\nabla L_{next,j}^T d<0\)。参考原始方法：[Sener & Koltun, 2018](https://proceedings.neurips.cc/paper/2018/hash/432aca3a1e345e339f35a30c8f65edce-Abstract.html)。这里不是论文方法的泛化保证。',
      '',
      '分别用普通加权损失、MGDA、小型MLP、线性模型、过去12小时验证、过去完整24小时验证、额外 Grid273 原生预测特征做了对照。验证保护的24个模型最终都退回原基座；新增跨赛道信息没有突破门槛。6系数版本进一步把最大修正限制到2%，平均拟合仅得到很小收益，逐历史日期约束则在最终起点无可用修正。这些结果支持“当前有限日期上的残差方向不稳定”，不能仅凭训练分数宣布有效，也不能断言已经证明唯一原因。',
      '',
      '**概率门控留下部分收益，尖峰仍然冲突。** `confident_mask1m` 的三个相对误差全部下降，但 ≥300万真实流量段给总体 MSE 增加约3.4146×10^9，抵消100万—300万段约1.4098×10^9 的下降。于是增加两项针对性对照：用预测概率保护300万以上尖峰，以及要求模型分布中的MSE不增加。',
      '',
      '`middle_confidence` 最终得到 **MAE +0.0037%、RMSE −0.0352%、MAPE +0.0689%、≥30万 +0.0878%、≥100万 +0.2371%**；部分收益保留，但还不能提交为均衡升级。`model_mse_guard` 虽让RMSE改善0.0094%，却让其余四项退步。预测流量段无法完全识别真实尖峰，因此不能用真实测试流量划段来“补救”，那会构成未来信息泄露。',
      '',
      '**模型内部的共同下降也不等于真实误差下降。** pareto_group 把预测投影到五个Bayes动作的区间；pareto_union 使用原始分布与校准分布全部动作的共同区间。它们通过了模型分布内逐点五风险不增加的计算检查，但真实历史五项均小幅变差。',
      '',
      r'关键在于边际校准 \(P(Y\le q_\tau(X))\approx\tau\) 不推出条件校准 \(P(Y\le q_\tau(X)\mid X)=\tau\)。不同Cell、时段和尖峰形态可以互相抵消边际误差。依据不准确的条件分布得到的“安全方向”，仍可能在真实数据上反向。',
      '',
      '**官网案例能确定什么，不能确定什么。** 对同一隐藏测试目标，已评分预测A/B和预测间距离D可以精确给出混合后的MSE：',
      '',
      r'\[MSE((1-a)A+aB)=(1-a)MSE_A+aMSE_B-a(1-a)\,D,\quad D=N^{-1}\|A-B\|^2.\]',
      '',
      'CSV 列名和时间戳已核对。Second Guarded 的九输入重建与上述恒等式复核得到RMSE 863985.511623，和官网863985.5115的差异仅来自显示取整。已保存的官网分析只作诊断，没有反推隐藏标签，也没有按官网反馈拟合新权重。',
      '',
      'Clean7→MAPE/300k Hunter 的MSE初始导数为正，任何正权重凸混合都会使其官网RMSE更差。相反，新1m Hunter虽然全量RMSE很差，但与Clean7的小比例混合的RMSE初始导数为负，说明存在互补误差；预声明示例25%混合的RMSE为862825.2689。这个恒等式不能确定混合后的MAE和三项MAPE，因而不能凭它直接交一个未经同窗验证的融合文件。',
      '',
      '**数据边界与可复现性。** 本轮新增训练数据只读周一至周五的1438行；周日行在CSV解析前跳过。各起点只用严格早于起点的目标，625与861的重叠目标去重，保留当时最新已发出的预测。标准化、概率校准、训练与内层验证都遵循该边界。',
      '',
      '历史起点的实际未来标签及更晚预测缓存被整体改写后，新增特征、CDF校准和6系数拟合不变；8个保存的神经残差模型重放误差为0；解析梯度与数值差分最大差约4.17×10^−9。检查记录为 `verification.json`。正式1728没有可见未来标签，不能把该点的空扰动测试称作额外证据。',
      '',
      '这些检查仅覆盖新增修正层。旧基座和旧候选选择已经使用过周日/历史窗口；旧Clean7文档中的“全链路零泄露”不能沿用。发现旧L33分位数的q50索引错置、正式与历史锚点/保护不一致、旧Grid融合特征含后续选型信息；本轮使用明确21分位数和同一父预测，并排除旧Grid混合缓存。旧“LoRA”描述也与安装环境不符：对应环境没有peft，实际是全量微调。这些事实限制证据强度，不能靠新一轮测试抹掉。',
      '',
      '运行缓存重放无需重新打开周日数据。安装版本见 `remote_runtime.json` 与 `summary.json.local_runtime`。CPU可运行 `python cdf_joint.py`、`python day_robust.py`、`python pareto_projection.py`、`python peak_protected.py`；5090环境运行 `python train_conflict.py`、`python train_guarded_conflict.py`、`python train_guarded_conflict.py --validation-rows 288`、`python train_guarded_conflict.py --validation-rows 288 --grid`，再运行 `python verify_round.py`。最后 `python build_report.py` 从保存预测重新评分并生成本文。所有神经训练固定seed1903。`prepare_*` 是旧本地资产的导入脚本；独立重放直接用随本轮保存的 `inputs/`，不依赖未上传的旧模型目录。',
      '',
      '本轮结论：可保留概率门控和中流量保护作为部分有效组件，但没有合格的均衡新版本。下一轮若继续，应先验证条件分布对尖峰与中流量的区分能力及跨日期稳定性；不应根据这22组结果反向选符号、连续扫阈值，或把旧版CSV换名当作新成果。没有消耗当前剩余的官网机会。',
      '']
    (P/'README.md').write_text('\n'.join(lines),encoding='utf8')
    print(json.dumps({'variants':len(rows),'qualified':qualified,'record_targets':best.tolist(),'status':result['status']},ensure_ascii=False))


if __name__=='__main__':main()
