"""Cell30 leaderboard snapshot, verified event-gate experiments and diagnosis."""
from round25_cell30 import *
import copy,platform

def main():
    d=Data();assert TRACK=='cell30' and THRESHOLDS==(3e5,1e6) and len(d.columns)==30
    assert d.values[d.values>0].min()>=1
    aa={o:load(o) for o in ALL};screen=read(OUT/'screen.json');assert screen['complete'] and len(screen['rows'])==8
    cache={};checked=0;model_count=0;rows=[]
    for row in screen['rows']:
        ps={}
        for rec in row['records']:
            o=rec['origin'];a=aa[o];p=np.load(OUT/'runs'/row['name']/f'prediction_{o}.npy');ps[o]=p
            if rec.get('fallback'):replay=a['b']
            else:
                key=rec['modeldir']
                if key not in cache:
                    delta=np.zeros_like(a['b'])
                    for g in range(5):
                        models=[lgb.Booster(model_str=(OUT/key/f'g{g}_h{h}.txt').read_text(encoding='utf-8')) for h in range(2)]
                        target=np.arange(30)%5==g;delta[:,target]=choose(a,models,target)[0];model_count+=2
                    delta[~support(o)]=0;cache[key]=delta
                replay=a['b']+row['amount']*cache[key]
                assert rec['last_label']<o
            np.testing.assert_array_equal(p,replay)
            assert p.shape==(289,30) and np.isfinite(p).all() and p.min()>=0
            assert np.max(abs(p-a['b'])/np.maximum(a['b'],1))<=.05*row['amount']+1e-7
            checked+=1
        assert assess(d,aa,ps)==row['vs_round11'] and assess(d,aa,ps,'r06')==row['vs_round06'];rows.append(row)
    # Verify recomputed features and training labels when all unknown outcomes change.
    o=1008;other=copy.deepcopy(d);other.values[o:]=1e12
    for s in [t for t in ALL if t<=o]:
        a=aa[s];x=features(other,s,a['b'],a['p'],a['spread']);np.testing.assert_array_equal(x,a['x'])
    pack=mature(d,aa,o);pack2=mature(other,aa,o)
    for k in pack:np.testing.assert_array_equal(pack[k],pack2[k])
    cells=np.arange(30)%5!=0;changed={k:v.copy() for k,v in pack.items()};changed['y'][:,~cells]=1e12
    for half in range(2):
        first=training_data(pack,cells,half,'equal');second=training_data(changed,cells,half,'equal')
        for a,b in zip(first,second):np.testing.assert_array_equal(a,b)
        m=train_model(pack2,cells,half,'equal',8)
        saved=lgb.Booster(model_str=(OUT/f'models/equal_l8/{o}/g0_h{half}.txt').read_text(encoding='utf-8'))
        x=action_features(aa[o]['x'][:,~cells],aa[o]['b'][:,~cells],aa[o]['z'][:,~cells])
        np.testing.assert_array_equal(m.predict(x,num_threads=2),saved.predict(x,num_threads=2))
    # Synthetic check independently matches the exact non-RMSE contributions and
    # the explicitly declared first-order RMSE proxy (half the relative MSE change).
    y=np.tile(np.array([1e5,5e5,2e6,4e6]),(8,1));b=y*1.1
    z=np.stack([b*t for t in [-.01,-.005,0,.005,.01,.015]],-1);base=metrics(y,b)
    for loss in ['equal','absolute']:
        target=benefit(y,b,z,np.ones_like(y),loss).mean((0,1))/100
        weights=np.array([.2]*5 if loss=='equal' else [.3,.3,2/15,2/15,2/15]);expected=[]
        for action in range(6):
            s=metrics(y,b+z[...,action]);ratios=np.array([s[k]/base[k]-1 for k in KEYS]);ratios[1]=.5*((s['RMSE']/base['RMSE'])**2-1)
            expected.append(-weights@ratios)
        np.testing.assert_allclose(target,expected,rtol=1e-12,atol=1e-12)
    # Keep a representative that improves a majority of intervals; not a promotion.
    eligible=[r for r in rows if r['promoted']]
    selected=max(eligible,key=lambda r:r['vs_round11']['comparison']['gain_percent']) if eligible else None
    majority=[r for r in rows if r['vs_round11']['comparison']['fold_wins']>3]
    representative=selected or max(majority or rows,key=lambda r:r['vs_round11']['comparison']['gain_percent'])
    counts=np.sum([r.get('chosen_counts',[0]*6) for r in representative['records'] if r['origin']<1728],axis=0)
    stratified=[]
    for label,lo,hi in [('low',0,3e5),('middle',3e5,1e6),('high',1e6,np.inf)]:
        ratios=[];freq=[]
        for o in ORIGINS:
            a=aa[o];y=d.values[o:o+289];p=np.load(OUT/'runs'/representative['name']/f'prediction_{o}.npy');mask=(y>=lo)&(y<hi)
            s=metrics(y[mask],p[mask]);r=metrics(y[mask],a['b'][mask]);ratios.append([s[k]/r[k] for k in KEYS[:3]]);freq.append(int(mask.sum()))
        stratified.append(dict(group=label,counts=freq,gains=dict(zip(KEYS[:3],(100*(1-np.mean(ratios,0))).tolist()))))
    candidate=None
    if selected:
        file=OUT/'submissions/cell30_FULL_FUSION_ROUND25.csv';file.parent.mkdir(exist_ok=True)
        csv(d,np.load(OUT/'runs'/selected['name']/'prediction_1728.npy'),file);tab=pd.read_csv(file)
        assert tab.shape==(289,31) and tab.columns.tolist()==['timestamp',*d.columns]
        assert pd.DatetimeIndex(pd.to_datetime(tab.timestamp)).equals(d.timestamps[1728:])
        assert np.isfinite(tab[d.columns].to_numpy()).all() and (tab[d.columns]>=0).all().all();candidate=file.name
    board=read(OUT/'leaderboard_snapshot.json')
    write(OUT/'comparison.json',dict(rows=rows,selected=selected,candidate=candidate,exposed_history=True,automatic_submission=False))
    write(OUT/'diagnostics.json',dict(representative=representative['name'],chosen_sources=dict(zip(NAMES,counts.tolist())),
        true_flow_strata=stratified,diagnostic_only=True,overlapping_forecast_events=True))
    write(OUT/'verification.json',dict(predictions_replayed=checked,models_reloaded=model_count,cell30_thresholds=True,
        prefix_features=True,future_label_mutation=True,new_layer_group_labels_isolated=True,retrained_prediction_exact=True,
        cost_label_formula=True,source=sha(__file__),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,lightgbm=lgb.__version__))
    (OUT/'requirements.cpu.txt').write_text(f'numpy=={np.__version__}\npandas=={pd.__version__}\nlightgbm=={lgb.__version__}\n',encoding='utf-8')
    lines=['# Round25：Cell30排行榜差距与事件门控','',
        '**已读取2026-11-03门户，完成8个固定配置，未提交、未设最终文件。**用户本轮转回Cell30综合优化，不沿用Grid273双指标专项。','',
        '## 当前榜单缺口','', '|指标|XMTech榜单最佳|名次|当前第一|第一成绩|我们所需降幅|','|---|---:|---:|---|---:|---:|']
    for r in board['rows']:lines.append(f'|[{r["metric"]}]({r["source"]})|{r["our_score"]:.4f}|{r["our_rank"]}|{r["leader"]}|{r["leader_score"]:.4f}|{r["needed_reduction_percent"]:.4f}%|')
    margin=100*(30.5466-30.5415)/30.5466
    lines += ['',f'Masked@3e5对第二名仅领先{margin:.4f}%，需要保护。当前门户明确显示：没有指定最终提交时各指标独立取历史最好；因此上表不是一份CSV的五项成绩。不能用它承诺单文件已达到全部成绩。',
        '', '## 我们的实际单文件记录','', '|文件|MAE|RMSE|MAPE|Masked@3e5|Masked@1e6|','|---|---:|---:|---:|---:|---:|']
    for rec in board['own_submissions']:lines.append('|'+rec['file']+'|'+'|'.join(f'{rec["metrics"][k]:.4f}' for k in KEYS)+'|')
    lines += ['',f'来源：[已登录门户提交记录]({board["submission_source"]})。早期final_fusion贡献MAE和Masked@3e5最佳，anti_overfit贡献RMSE最佳，Round11贡献MAPE和Masked@1e6最佳。**最新不等于各项最好。**',
        '', '## 本轮优化与结果','',
        '复用现有预测，训练小型回归树估计何时换用专家有利。两组历史时间块分别拟合，只有同一修正均被判断有利时才采用；目标小区组不参与新增层拟合。训练只读取公开成熟标签，排行榜分数不传入训练程序。',
        '', '|配置|相对Round11平均改善|改善指标|改善区间|稳定验收|','|---|---:|---:|---:|---|']
    for r in rows:
        c=r['vs_round11']['comparison'];lines.append(f'|{r["name"]}|{c["gain_percent"]:+.6f}%|{c["metric_wins"]}/5|{c["fold_wins"]}/6|{r["promoted"]}|')
    lines += ['',('有候选通过历史综合验收，仍未官方测试。' if selected else '**没有合格综合升级，不导出新推荐CSV，不替换旧方案。**'),
        '',f'多数区间改善的代表分支：{representative["name"]}。','', '|指标|相对Round11历史改善|','|---|---:|']
    for k,v in representative['vs_round11']['comparison']['metric_gains'].items():lines.append(f'|{k}|{v:+.6f}%|')
    lines += ['', '这些改善不能从官网差距中直接扣除：参考文件、评价日期和数据均不同。','',
        '## 缺失点与下一步取舍','',
        '1. 当前有三类不同优势的历史文件；继续只优化Round11可能忽略旧方案的绝对误差稳定性。旧anti已作为本轮一个候选方向，但模型选择仍须经历史验证，不能拿隐藏成绩直接拟合混合比例。',
        '2. 新门控能够改善大流量相关误差，但是否同时保护整体MAPE和Masked@3e5必须看结果。若只追回RMSE却失去原有优势，不满足本轮综合目标。',
        '3. 既有Round14诊断表明百万以上样本贡献大部分平方误差，后段误差也更大；本轮事件模型是对该线索的实际检验，不是仅重复调整同一组常数。按真实流量分组只用于事后诊断，不能用于未来路由。',
        '4. 榜单只有聚合分数，无法据此知道其他队伍的算法，也不能确定哪一个未来小区/时点出了错。反复使用的六折和时间块一致判断都不能替代独立测试。',
        '', '代表分支真实流量分层：','', '|范围|MAE改善|RMSE改善|MAPE改善|','|---|---:|---:|---:|']
    for r in stratified:lines.append(f'|{r["group"]}|{r["gains"]["MAE"]:+.6f}%|{r["gains"]["RMSE"]:+.6f}%|{r["gains"]["MAPE"]:+.6f}%|')
    lines += ['', '## 复现','',f'已加载重放{model_count}个树模型、{checked}份预测，核对Cell30阈值、未来标签和特征隔离、目标组标签隔离、重训确定性与代价标签公式。原始上游专家沿用冻结缓存，本轮不声称重新审计全部上游训练。',
        f'本轮配置记录计算时间合计{sum(r["seconds"] for r in rows):.2f}秒，CPU；不包含数据准备和报告核验。未调用GPU重训基础模型。',
        '', '安装requirements.cpu.txt，解压发布包后运行：','', '```text',
        'python portal_routes_20261031/round25_cell30.py run','python portal_routes_20261031/round25_report.py','```','',
        '发布包已含prepared，无需prepare；从头运行先将round25_cell30_20261103/runs改名保存。只核对结果执行report。种子42、LightGBM确定性双线程。']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('VERIFIED25',checked,'models',model_count,'selected',None if selected is None else selected['name'],flush=True)

if __name__=='__main__':main()
