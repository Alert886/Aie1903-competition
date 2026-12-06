"""Recompute specialist rankings, export honest candidates, verify artifacts."""
from round17_specialists import *

def main():
    d=Data();rows=[];checked=0
    base={o:load(o)['b'] for o in ALL};mape={o:load(o)['m_best'] for o in ALL}
    pool={'incumbent_round16':base,'incumbent_round10_mape':mape}
    folders=list((OUT/'empirical').glob('*/result.json'))+list((OUT/'specialist_gate').glob('*/result.json'))+list((OUT/'lstm').glob('*/*/result.json'))+list((OUT/'trees').glob('*/result.json'))+list((OUT/'shrinkage').glob('*/result.json'))+list((OUT/'support').glob('*/result.json'))
    for file in folders:
        folder=file.parent;ps={o:np.load(folder/f'prediction_{o}.npy') for o in ALL}
        for p in ps.values():assert p.shape==(289,273) and np.isfinite(p).all() and p.min()>=0;checked+=1
        row=read(file);fresh=assess(ps)
        for key in KEYS:np.testing.assert_allclose(fresh['mean_metrics'][key],row['mean_metrics'][key],rtol=1e-10)
        name=folder.relative_to(OUT).as_posix();pool[name]=ps;rows.append(dict(name=name,**fresh))
    for name,ps in [('incumbent_round16',base),('incumbent_round10_mape',mape)]:rows.append(dict(name=name,**assess(ps)))
    selected={};submissions=OUT/'submissions';submissions.mkdir(exist_ok=True)
    for task in TASKS[:5]:
        key=KEY[task];reference=mape if task=='mape' else base
        refs=np.array([evaluate(d,o,reference[o])[key] for o in ORIGINS]);ranking=[]
        for r in rows:
            values=np.array([s[key] for s in r['scores']]);gain=100*(1-values/refs)
            ranking.append(dict(name=r['name'],mean=float(values.mean()),fold_gains=gain.tolist(),
                                gain_percent=float(gain.mean()),fold_wins=int((gain>1e-9).sum())))
        ranking.sort(key=lambda r:r['mean']);best=ranking[0]
        # No invented championship: new winner is a historical candidate only.
        name=f'grid273_R17_BEST_{task.upper()}.csv';csv(d,pool[best['name']][1728],submissions/name)
        champion_folder=OUT/'champions'/task;champion_folder.mkdir(parents=True,exist_ok=True)
        for o,p in pool[best['name']].items():np.save(champion_folder/f'prediction_{o}.npy',p)
        table=pd.read_csv(submissions/name);assert table.columns.tolist()==['timestamp']+d.columns and len(table)==289
        np.testing.assert_allclose(table[d.columns],pool[best['name']][1728],rtol=1e-10,atol=1e-8)
        selected[task]=dict(**best,file=name,sha256=sha(submissions/name),official_score=None,
                            old_mean=float(refs.mean()),mean_metrics=next(r['mean_metrics'] for r in rows if r['name']==best['name']),ranking=ranking)
    gates=[]
    for f in (OUT/'fixed_controller').glob('*/result.json'):
        r=read(f);r.pop('name');gates.append(dict(name=f.parent.relative_to(OUT).as_posix(),**r))
    for f in (OUT/'joint_gate').glob('*/result.json'):
        r=read(f);gates.append(dict(name=f.parent.relative_to(OUT).as_posix(),**{k:r[k] for k in ['comparison','mean_metrics','scores']}))
    for f in (OUT/'neural_gate').glob('*/result.json'):
        r=read(f)
        for mode,score in r['results'].items():gates.append(dict(name=(f.parent/mode).relative_to(OUT).as_posix(),**score))
    qualified=[];base_means=assess(base)['mean_metrics']
    for r in gates:
        ps={o:np.load(OUT/r['name']/f'prediction_{o}.npy') for o in ALL};fresh=assess(ps)
        for p in ps.values():assert p.shape==(289,273) and np.isfinite(p).all() and p.min()>=0
        for key in KEYS:np.testing.assert_allclose(fresh['mean_metrics'][key],r['mean_metrics'][key],rtol=1e-10)
        r['qualifies']=bool(qualifies(r['comparison'],6) and sum(r['mean_metrics'][k]<base_means[k] for k in KEYS)>=4)
        checked+=7
        if r['qualifies']:qualified.append(r)
    best_gate=max(qualified,key=lambda r:(r['comparison']['metric_wins'],r['comparison']['gain_percent'])) if qualified else None
    if best_gate:
        csv(d,np.load(OUT/best_gate['name']/'prediction_1728.npy'),submissions/'grid273_FULL_FUSION_ROUND17.csv')
    write(OUT/'comparison.json',dict(specialists=selected,all_candidates=rows,gates=gates,selected_gate=best_gate,
          predictions_checked=checked,exposed_history=True,official_round17_scores=None))
    lines=['# Round17：Grid273 单项专家及联合门控','',
      '目标：五个单项目标分别优化，再检验融合。以下均为已暴露、相互重叠的六折历史回测；没有自动提交，没有官方Round17分数。不能称为排行榜冠军。','',
      '|单项目标|此前对应参考|当前历史最小均值|逐折相对改善均值|改善区间|来源|','|---|---:|---:|---:|---:|---|']
    for t,r in selected.items():lines.append(f"|{KEY[t]}|{r['old_mean']:.6f}|{r['mean']:.6f}|{r['gain_percent']:+.4f}%|{r['fold_wins']}/6|{r['name']}|")
    lines+=['','## 每份单项CSV的完整代价','',
      '下面每行对应同一个候选文件的历史五项均值；不能把各行最小值拼成一份完整融合的成绩。','',
      '|文件目标|MAE|RMSE|MAPE|Masked>=1e4|Masked>=1e5|','|---|---:|---:|---:|---:|---:|']
    for task,r in selected.items():lines.append('|'+task+'|'+ '|'.join(f"{r['mean_metrics'][k]:.4f}" for k in KEYS)+'|')
    lines+=['','MAPE参考为Round10已有最佳单项；其余为Round16完整融合。相对改善先逐折求比值再平均，因此不等于两列均值的直接比值。文件在submissions下，BEST标记仅表示本地候选集合内历史最优。',
      '',f'联合门控合格数：{len(qualified)}/{len(gates)}。'+('最终候选：'+best_gate['name'] if best_gate else '本轮尚无满足至少四项改善、多数区间改善、最差单折指标退步不超过2%的新完整融合；继续保留Round16。'),
      '', '## 主要结论与限制','',
      '- 两个阈值目标不应提前合并。独立目标与双阈值等权LSTM结果见lstm目录；相同网络结构并不能保证共同目标达到各单项最低。',
      '- 阈值专家允许在所有位置输出不低于阈值的值；计分集合由真实值决定，这对该单项成立，但会在其他流量区间造成严重误差。',
      '- 单项模型互补不等于可部署门控能够识别正确专家。joint_gate中的oracle_NOT_DEPLOYABLE只用于诊断上界，不用于任何CSV。',
      '- 门控仅使用已成熟的旧起点预测和真值；重复时刻降权，未覆盖时钟位置回退。神经门控另有过去时间段验证，不使用本次外层目标选择每折权重。',
      '- 各结构与超参数仍通过这六个已暴露区间筛选，可能过拟合；不作统计显著性或官方名次承诺。',
      '- 本轮MAE最优来自RMSE专家与Round16各占一半，因此二者可以共享主要预测分支；MAPE与两个阈值目标仍分别保留。两个阈值专家的逐项最低点不能通过简单平均同时实现。',
      '- 600步延长到1800步后，独立MAE/RMSE/MAPE/1e5 LSTM的历史目标均变差，只有1e4小幅改善；长训MAPE虽然单独变差，但与旧方案做小权重对数融合产生互补。',
      '- 测试了目标匹配的加权经验决策、单项/双阈值LSTM、单项凸门控、残差树、固定比例收缩、时间跨度保护、神经门控、最差风险目标、过去风险反馈及低维固定适用性规则。',
      '- 收缩比例和固定规则在这六折上筛选，属于探索性调参分；support目录的跨度保护是在首轮结果后追加的统一对照，不是新的独立验证。',
      '', '## 复现','',
      '将本轮归档解压到competition目录，数据/代码/缓存路径保持相邻。CPU复算安装requirements.cpu.txt；GPU训练使用Python3.12与requirements.remote.lock.txt，PyTorch从官方cu130索引安装。归档自带prepared冻结预测，因此重放不需要下载原预训练模型。',
      '为避免分发大量可立即重建的重复数组，归档省略support/fixed_controller的预测数组及神经门控逐点weights数组；保留结果记录、检查点及其他预测。先执行下面三个重建命令，再复算报告。不要运行prepare，除非另外恢复了Round09/10/16原始归档。',
      '```text','python portal_routes_20261031/round17_specialists.py checks',
      'python portal_routes_20261031/round17_support.py',
      'python portal_routes_20261031/round17_fixed_controller.py',
      'python portal_routes_20261031/round17_fixed_controller.py --soft',
      'python portal_routes_20261031/round17_report.py',
      '```', '', '重新训练/研究示例（已有complete.json的LSTM运行会跳过；在独立解压目录移走对应lstm子目录后重训可保留原权重）：','```text',
      'python portal_routes_20261031/round17_specialists.py empirical',
      'python portal_routes_20261031/round17_specialists.py train --task mae --steps 600',
      'python portal_routes_20261031/round17_gate.py --task masked1e5 --mode regime --neural',
      'python portal_routes_20261031/round17_neural_gate.py --kind linear --budget 0.1 --robust',
      'python portal_routes_20261031/round17_checks.py',
      'python portal_routes_20261031/round17_checks.py --torch','```',
      '', '理论参考：[Making and Evaluating Point Forecasts](https://arxiv.org/abs/0912.0902)。这是标准损失对齐与条件专家设计，不声称发明新算法。']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({t:{k:v[k] for k in ['name','mean','gain_percent','fold_wins']} for t,v in selected.items()},indent=2));print('GATES',len(qualified),len(gates))

if __name__=='__main__':main()
