"""Diagnostic evidence and complete new-route results, without oracle promotion."""
from round31_new_routes import *

def main():
    d=Data();aa=load();y=np.stack([d.values[o:o+289] for o in ORIGINS]);b=np.stack([aa[o]['b'] for o in ORIGINS]);e=y-b
    refs=np.array([two(yy,bb) for yy,bb in zip(y,b)]);bands=[];predbands=[]
    for name,lo,hi in [('low',0,3e5),('middle',3e5,1e6),('high',1e6,np.inf)]:
        mask=(y>=lo)&(y<hi)
        bands.append(dict(name=name,count=int(mask.sum()),mae_share=float(abs(e)[mask].sum()/abs(e).sum()),
            mse_share=float((e[mask]**2).sum()/(e*e).sum())))
    for lo,hi in [(0,3e5),(3e5,1e6),(1e6,2e6),(2e6,np.inf)]:
        mask=(b>=lo)&(b<hi);predbands.append(dict(lower=lo,upper=None if np.isinf(hi) else hi,count=int(mask.sum()),
            residual_median=float(np.median(e[mask])),residual_mean=float(e[mask].mean()),under_fraction=float((e[mask]>0).mean())))
    tail=abs(e)>=np.quantile(abs(e),.95);med=np.median(e,axis=1);oracles=[]
    for name,offset in [('global_median',np.median(e)),('cell_median',np.median(e,axis=(0,1))[None,None,:]),('fold_cell_median',med[:,None,:])]:
        p=np.maximum(0,b+offset);scores=np.array([two(yy,pp) for yy,pp in zip(y,p)])
        oracles.append(dict(name=name,gains=dict(zip(KEYS[:2],(100*(1-(scores/refs).mean(0))).tolist())),promotable=False))
    for style in ['equal','proportional']:
        for width in [1,13,73]:
            total=uniform_filter1d(e.sum(-1),width,axis=1,mode='nearest');share=np.ones_like(b)/30 if style=='equal' else b/b.sum(-1,keepdims=True)
            p=np.maximum(0,b+total[...,None]*share);scores=np.array([two(yy,pp) for yy,pp in zip(y,p)])
            oracles.append(dict(name=f'true_total_{style}_smooth{width}',gains=dict(zip(KEYS[:2],(100*(1-(scores/refs).mean(0))).tolist())),promotable=False))
    cross=np.corrcoef(e.reshape(-1,30),rowvar=False);eig=np.linalg.eigvalsh(np.cov(e.reshape(-1,30),rowvar=False))
    diagnostic=dict(bands=bands,prediction_bands=predbands,top5pct_error_mae_share=float(abs(e)[tail].sum()/abs(e).sum()),
        top5pct_error_mse_share=float((e[tail]**2).sum()/(e*e).sum()),adjacent_fold_cell_bias_sign_agreement=float(np.mean(np.sign(med[1:])==np.sign(med[:-1]))),
        mean_residual_crosscell_correlation=float(cross[np.triu_indices(30,1)].mean()),first_factor_variance_share=float(eig[-1]/eig.sum()),
        oracle_diagnostics=oracles,oracle_predictions_exported=False,observations_are_overlapping_forecast_events=True)
    write(OUT/'diagnostic.json',diagnostic)
    rows=[];tops=[]
    for branch in ['periodic','analog','rank','state']:
        screen=read(OUT/branch/'screen.json');assert screen['complete']
        subset=[dict(branch=branch,**r) for r in screen['rows']];rows+=subset
        tops.append(max(subset,key=lambda r:min(r['report']['gains'].values())))
    qualified=[r for r in rows if r['report']['reaches_target']]
    write(OUT/'comparison.json',dict(rows=rows,branch_tops=tops,target_candidates=qualified,complete=True))
    paths=[]
    if qualified:
        for r in qualified:
            dest=OUT/'qualified';dest.mkdir(exist_ok=True);path=dest/(r['branch']+'_'+r['name']+f'_a{r["amount"]}.csv')
            csv(d,np.load(OUT/r['folder']/'prediction_1728.npy'),path);paths.append(path.name)
    write(OUT/'decision.json',dict(target_reached=bool(qualified),csvs=paths,automatic_submission=False,baseline='Round11',required_gain_each_percent=5))
    text=['# Cell30 Round31：MAE瓶颈与新方向','',
        '**90个候选完成，未达到MAE、RMSE各改善5%；未导出新达标CSV，未提交比赛。**' if not qualified else '**发现历史目标候选，尚未独立验证或提交。**','',
        '## 为什么MAE一直降不下来','',
        '1. **此前的重点流量段不足以解决主要绝对误差。** 真实百万以上流量贡献80.916%绝对误差、95.727%平方误差；30万至100万仅占16.735%绝对误差。若其他段完全不变，单靠中段达到全局MAE下降5%，需要中段绝对误差下降约29.9%。真实分段仅用于这项诊断，预测时不能读取真实所属段。',
        '2. **少量大误差强烈影响RMSE，但均值补偿并不等于MAE最优。** 最大5%绝对误差事件贡献30.461%绝对误差、74.599%平方误差。按预测值100万至200万分组时，实际残差中位数约4.61万，均值约21.95万；将预测普遍抬高到均值附近，会把多数普通点推过中位数。这与MAE对应条件中位数、MSE对应条件均值的标准决策理论一致。',
        '3. **偏差并不稳定，突发相关性也很短。** 相邻历史折的小区偏差符号一致率65.33%；残差平均自相关从5分钟0.534降至1小时0.054，3小时接近0。延长最近偏差的作用时间容易误修后段；这不证明所有长程信息都不存在。',
        '4. **空间共享纠错不一定能兼顾MAE。** 小区残差平均交叉相关仅0.0114。即使用未来真实总量进行不可部署的乐观诊断，均分总量误差可令RMSE改善约5.02%，但MAE退步约4.85%。所以没有把层级一致性当作一定有效的技巧。',
        '5. **仅修正固定偏置也不够。** 用整个验证区间真值为每个小区拟合常数中位偏置，MAE也仅改善约1.91%。这是事后诊断，不是可部署模型，也不是任意算法的精度上限。','',
        '以上基于已重复使用且有重叠的六折预测事件，不是独立样本推断。证据支持当前瓶颈更像“提前识别局部突发与状态变化”，而不是再多训练几轮或统一缩放流量；这仍是研究判断，不是不可达证明。','',
        '## 已执行的新路线','',
        '|路线|实际变化|配置与候选数|','|---|---|---|',
        '|稳健周期回归|每小区原始幅度傅里叶+平滑LAD/平方损失，时间衰减，阻尼趋势|8种拟合×3比例=24|',
        '|历史轨迹类比|用已完整成熟的289步历史轨迹，按输入形状/时刻找跨小区邻居，输出加权中位数或均值|8种×3比例=24|',
        '|分层条件中位数|按预测流量分箱，小区残差向全网同箱收缩，重复时间降权|8种×3比例=24|',
        '|短期状态修正|从最近已观测1/3/12点估计创新，仅按衰减状态传播，不读取未来新观测|18|','',
        '全部在CPU完成，无需重训基础模型或重复启动GPU。仅原始公开历史或既有冻结预测进入训练；没有使用官方隐藏成绩拟合。','',
        '## 各路线的内部结果','',
        '按两项中较弱改善排序，以下均未达标，不作为新交付。','',
        '|路线|代表分支|MAE改善|RMSE改善|双指标改善区间|','|---|---|---:|---:|---:|']
    for r in tops:
        a=r['report'];text.append('|%s|%s，比例%s|%+.6f%%|%+.6f%%|%d/6|'%(r['branch'],r['name'],r['amount'],a['gains']['MAE'],a['gains']['RMSE'],a['fold_wins']))
    text+=['','## 复现与边界','',
        '代码：round31_new_routes.py periodic/analog/rank；round31_state.py；round31_report.py；round31_verify.py。依赖numpy、pandas、scipy及前序公共模块，不需要新增服务。每起点原始预测、参数/邻居索引、配置、日志与全部90个候选都保留。',
        '邻居轨迹的最后一个真实标签严格小于预测起点；前缀变异检查覆盖第289步。状态估计只读取此前观测和已生成预测曲线。条件中位数只用成熟历史标签。诊断中的未来真值只保存在诊断统计，不产生预测文件。',
        '这轮结果没有改变Round29交付文件，不向比赛门户提交。对新算法族不能承诺现有6天数据必然支持双指标各5%。','',
        '## 理论来源','',
        '- Gneiting, Quantiles as Optimal Point Predictors：https://stat.uw.edu/research/preprints/tech-report/quantiles-optimal-point-predictors （检索索引可读，正文页面本次502；仅引用摘要中的分位数与损失一致性结论）。',
        '- Hyndman等，Forecasting: Principles and Practice，层级预测与预测协调：https://otexts.com/fpp3/hierarchical-forecasting.html （已读取正文）。',
        '上述是标准理论参考；本项目未复现或声称提出新论文算法。','']
    (OUT/'README.md').write_text('\n'.join(text),encoding='utf-8')
    print('REPORT31',len(rows),'qualified',len(qualified),flush=True)

if __name__=='__main__':main()
