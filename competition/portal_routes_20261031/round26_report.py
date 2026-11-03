"""Verify Round26 replay and report strengths, failures and reused-history limits."""
from round26_cell30 import *
import copy,platform,scipy

def main():
    d=Data();aa={o:load(o) for o in ALL};screen=read(OUT/'screen.json')
    assert screen['complete'] and len(screen['rows'])==12 and THRESHOLDS==(3e5,1e6)
    count=0;modelcount=0;rows=screen['rows'];models_failed=0
    for row in rows:
        ps={}
        for rec in row['records']:
            o=rec['origin'];a=aa[o];folder=OUT/'runs'/row['name'];delta=np.zeros_like(a['b'])
            if not rec.get('fallback'):
                assert rec['last_label']<o
                models=read(folder/f'models_{o}.json');pack=mature(d,aa,o)
                for g,model in enumerate(models):
                    c=np.array(model['coefficients']);assert c.min()>=0 and c.reshape(3,3).sum(1).max()<=.5000001
                    ix=np.arange(5 if row['guard']=='global' else 8)
                    assert max(np.array(model['training_ratios'])[ix])<=1+1e-7
                    target=np.arange(30)%5==g;delta[:,target]=apply(a,model,row,target)
                    if row['guard']=='blocks':
                        cells=~target;y=pack['y'][:,cells];b=pack['b'][:,cells];z=pack['z'][:,cells]
                        x=design(b,z,row['gate'],model['calibration']);w=weights(pack['times'],24)
                        for half in [0,1]:
                            take=(pack['times']//144)%2==half
                            assert max(Risk(y[take],b[take],x[take],w[take]).calculate(c)[0][5:])<=1+1e-7
                    models_failed+=not model['accepted'];modelcount+=1
                delta[~support(o)]=0
            p=np.load(folder/f'prediction_{o}.npy');np.testing.assert_array_equal(p,a['b']+delta)
            assert p.shape==(289,30) and np.isfinite(p).all() and p.min()>=0
            assert np.max(abs(delta)/np.maximum(a['b'],1))<=.050001
            ps[o]=p;count+=1
        assert assess(d,aa,ps)==row['vs_round11']
    # Independent exact metric and finite-difference derivative checks, away from kinks.
    y=np.tile(np.array([1e5,4e5,8e5,2e6,3e6]),(12,1));b=y*np.array([1.2,.8,1.3,.7,1.1])
    rng=np.random.default_rng(42);x=rng.uniform(-.02,.02,(*b.shape,9))*b[...,None];c=np.linspace(.01,.09,9)
    risk=Risk(y,b,x,np.ones_like(y));ratios,grad=risk.calculate(c)
    p=b+x@c;actual=metrics(y,p);base=metrics(y,b);mid=(y>=3e5)&(y<1e6)
    sm=metrics(y[mid],p[mid]);bm=metrics(y[mid],b[mid])
    expected=[actual[k]/base[k] for k in KEYS]+[sm[k]/bm[k] for k in KEYS[:3]]
    np.testing.assert_allclose(ratios,expected,rtol=1e-12)
    finite=[]
    for j in range(9):
        step=np.eye(9)[j]*1e-5
        finite.append((risk.calculate(c+step)[0]-risk.calculate(c-step)[0])/2e-5)
    np.testing.assert_allclose(grad,np.array(finite).T,rtol=1e-5,atol=1e-8)
    # Changing unknown outcomes or held-out cell labels cannot affect the new fitted gate.
    o=1008;changed=copy.deepcopy(d);changed.values[o:]=1e12
    pack=mature(d,aa,o);pack2=mature(changed,aa,o)
    for k in pack:np.testing.assert_array_equal(pack[k],pack2[k])
    cells=np.arange(30)%5!=0;pack3={k:v.copy() for k,v in pack.items()};pack3['y'][:,~cells]=1e12
    for gate in ['soft','cdf']:
        cfg=next(r for r in CONFIGS if r['name']==f'{gate}_equal_blocks')
        fitted=train(pack,cells,cfg);mutated=train(pack3,cells,cfg)
        saved=read(OUT/'runs'/cfg['name']/f'models_{o}.json')[0]
        assert fitted==mutated and fitted==saved
        # Target forecast values remain fixed; these are new-layer isolation checks.
        np.testing.assert_array_equal(apply(aa[o],fitted,cfg,~cells),apply(aa[o],saved,cfg,~cells))
    # Step 289 remains unmodified when no previous mature horizon has this lead.
    assert not support(864)[288] and support(1008)[288]
    allgates=np.concatenate([gates(aa[o]['b'],'cdf',saved['calibration']).reshape(-1,3) for o in ALL])
    assert allgates.min()>=0;np.testing.assert_allclose(allgates.sum(1),1,atol=1e-14)
    # Cached early references are checked against their preserved actual submission files.
    replays={}
    for key,name in [('first','cell_30_submission.csv'),('anti','cell30_anti_overfit_fusion_submission.csv')]:
        expected=pd.read_csv(OUT/'reference_csvs'/name).iloc[:,1:].to_numpy();actual=aa[1728][key]
        np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-4)
        replays[key]=dict(max_absolute=float(abs(actual-expected).max()),mean_relative=float((abs(actual-expected)/np.maximum(expected,1)).mean()))
    anchors={name:assess(d,aa,{o:a['p'][...,j] for o,a in aa.items()}) for j,name in enumerate(NAMES)}
    eligible=[r for r in rows if r['promoted']];selected=max(eligible,key=lambda r:r['vs_round11']['comparison']['gain_percent']) if eligible else None
    representative=selected or max(rows,key=lambda r:r['vs_round11']['comparison']['gain_percent'])
    yy=np.concatenate([d.values[o:o+289] for o in ORIGINS]);bb=np.concatenate([aa[o]['b'] for o in ORIGINS]);mid=(yy>=3e5)&(yy<1e6)
    confusion=dict(middle_events=int(mid.sum()),middle_predicted_above_1m_percent=float(100*(bb[mid]>=1e6).mean()),
        middle_predicted_below_300k_percent=float(100*(bb[mid]<3e5).mean()))
    correlations=np.corrcoef(np.concatenate([aa[o]['z'].reshape(-1,3) for o in ORIGINS]).T).tolist()
    # Context only: previously observed public scores, never read by the training module.
    board=read(OUT/'prior_portal_snapshot.json');official={s['file']:s['metrics'] for s in board['own_submissions']}
    offbase=official['cell30_FULL_FUSION_ROUND11.csv']
    officialgains={name:{k:100*(1-official[file][k]/offbase[k]) for k in KEYS}
        for name,file in [('first','cell_30_submission.csv'),('anti','cell30_anti_overfit_fusion_submission.csv')]}
    candidate=None
    if selected:
        file=OUT/'submissions/cell30_FULL_FUSION_ROUND26.csv';file.parent.mkdir(exist_ok=True)
        csv(d,np.load(OUT/'runs'/selected['name']/'prediction_1728.npy'),file)
        tab=pd.read_csv(file);assert tab.shape==(289,31) and tab.columns.tolist()==['timestamp',*d.columns]
        assert pd.DatetimeIndex(pd.to_datetime(tab.timestamp)).equals(d.timestamps[1728:]);candidate=file.name
    write(OUT/'comparison.json',dict(rows=rows,selected=selected,candidate=candidate,anchors=anchors,exposed_history=True,automatic_submission=False))
    write(OUT/'diagnostics.json',dict(representative=representative['name'],confusion=confusion,clipped_direction_correlations=correlations,
        official_vs_round11=officialgains,official_snapshot_time=board['observed_at'],early_replays=replays,
        source_subset_limitation='Early final_fusion historical arrays unavailable; not included',
        forecast_windows=[dict(origin=o,start=str(d.timestamps[o]),end=str(d.timestamps[o+288])) for o in ALL],
        interpretation='Historical selection reuse and weekday-to-Saturday shift are plausible causes, not established from hidden labels.'))
    write(OUT/'verification.json',dict(predictions_replayed=count,models_reloaded=modelcount,optimizer_fallbacks=models_failed,
        exact_eight_metric_formula=True,analytic_gradient=True,training_constraints_checked=True,future_label_mutation=True,
        held_cell_label_mutation=True,retrained_exact=True,step289_support=True,nonnegative_and_5percent_cap=True,
        early_replays=replays,scope='New layer and preserved inputs; no full upstream refit audit',
        python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,source=sha(__file__)))
    (OUT/'requirements.cpu.txt').write_text(f'numpy=={np.__version__}\npandas=={pd.__version__}\nscipy=={scipy.__version__}\n',encoding='utf-8')
    lines=['# Round26：Cell30早期融合、中段保护与失配诊断','',
        '**完成预先登记的12个配置，300次小型门控拟合，84份预测；未提交。没有合格升级，保留Round11，不导出新推荐CSV。**' if not selected else '**候选通过历史验收，未提交。**','',
        '## 做了什么','',
        '复用已验证的初始方案、anti-overfit、Round06，相对Round11构造修正。每个流量段只拟合三个非负权重，共9个参数；修正不超过预测的5%。没有GPU重训基础模型，也没有增加新预训练模型。',
        '试验组合为：预测值软分段/成熟残差分布分段 × 五指标等权/前三指标优先 × 总体保护/额外中段保护/两组时间块分别保护。中段指真实流量[30万,100万)，仅训练风险和事后诊断读取真实分段，预测门控只使用可见数据。',
        '早期final_fusion（正式MAE最佳）的原始CSV及配方存在，但本地归档未找到完整六折缓存。本轮没有把它当作已恢复专家；也不从最终CSV反推历史。first与anti的正式预测已分别核对，anti只是容差一致，最大绝对差约0.0091。','',
        '## 结果','', '|配置|五指标平均改善|改善指标|改善区间|通过|','|---|---:|---:|---:|---|']
    for r in rows:
        c=r['vs_round11']['comparison'];lines.append(f'|{r["name"]}|{c["gain_percent"]:+.6f}%|{c["metric_wins"]}/5|{c["fold_wins"]}/6|{r["promoted"]}|')
    lines+=['','正数为误差下降；所有值均相对Round11，按六个区间的指标误差比取平均。不能解读为官网提升。',
        '',f'平均误差相对表现最好的研究分支：`{representative["name"]}`，**仍不合格**。','', '|指标|历史改善|','|---|---:|']
    for k,v in representative['vs_round11']['comparison']['metric_gains'].items():lines.append(f'|{k}|{v:+.6f}%|')
    lines+=['', '|真实流量段|MAE改善|RMSE改善|MAPE改善|','|---|---:|---:|---:|']
    for s in representative['vs_round11']['bands']:lines.append('|'+s['name']+'|'+'|'.join(f'{s["gains"][k]:+.6f}%' for k in KEYS[:3])+'|')
    lines+=['','## 为什么早期强方案没有直接救回综合成绩','',
        f'1. 门控确实存在分段错位：历史中段共有{confusion["middle_events"]}个预测事件，其中{confusion["middle_predicted_above_1m_percent"]:.2f}%被Round11预测为百万以上，{confusion["middle_predicted_below_300k_percent"]:.2f}%被预测为30万以下。存在折间重叠，这不是独立样本数。仅按预测阈值路由会漏掉约三分之一的真实中段。残差分布门控专门处理了这一问题，但本轮仍未转化为综合提升。',
        f'2. 最初方案和anti的裁剪修正方向相关系数为{correlations[0][1]:.6f}。它们对当前方案的新增方向高度相似；增加这两个权重不能提供两份独立信息。',
        '3. 验证排序与正式排序发生反转。下表只复用上一轮已记录的门户单文件成绩，不代表本轮重新读取排行榜；训练不使用这些成绩。','',
        '|anti相对Round11|MAE|RMSE|MAPE|Masked@3e5|Masked@1e6|','|---|---:|---:|---:|---:|---:|']
    lines.append('|六折历史|'+'|'.join(f'{anchors["anti"]["comparison"]["metric_gains"][k]:+.4f}%' for k in KEYS)+'|')
    lines.append('|已知正式成绩|'+'|'.join(f'{officialgains["anti"][k]:+.4f}%' for k in KEYS)+'|')
    lines+=['',f'正式成绩来源：[门户提交记录]({board["submission_source"]})，记录时间{board["observed_at"]}。',
        '4. 六个历史预测窗口主要覆盖周二至周五，正式目标主要是周六；历史样本也已多轮参与选择。这两点使历史小幅提升缺乏可靠迁移保证。日型偏移和反复选型是可能原因，聚合官方分数不足以确认是哪一种。',
        '5. 训练约束本身通过核验：300次优化均记录状态；约束使1152起点回到零修正，最严格块保护在正式起点也几乎完全回退。总体保护与额外中段保护结果几乎相同，说明中段约束在这些拟合中大多不活跃；强行放宽其他指标保护并不能满足本轮目标。',
        '', '## 后续取舍','',
        '不把这次极小RMSE收益包装成综合升级，不导出会损害Masked的推荐文件。下一步有意义的缺口是恢复早期final_fusion完整历史链路，以及研究能跨日期稳定迁移的误差模式；继续对这三个高度相似的旧输出扩大权重搜索价值有限。日型方法必须明确缺少可验证周六窗口，不能把周六修正当成已验证收益。',
        '', '## 验证与复现','',
        f'重放{count}份预测、加载{modelcount}套系数，核验五指标与中段三指标精确公式、解析梯度、训练约束、未来标签隔离、目标小区组隔离、重训一致、289步支持范围以及非负/5%上限。优化失败回退{models_failed}次。',
        '每折只读起点之前成熟的标签；重复时间戳逆频率加权，五个小区组留一组拟合新增层。上游专家仍是冻结缓存，这不是整个系统独立的交叉验证。最早两个起点因成熟样本不足保持原样。',
        f'12配置记录计算时间共{sum(r["seconds"] for r in rows):.2f}秒（CPU，不含准备和核验），无需占用5090。模型拟合无随机采样；合成验证种子42。',
        '', '发布包含prepared和完整结果，安装requirements.cpu.txt后：','', '```text',
        'python portal_routes_20261031/round26_report.py',
        '# 重新拟合前将round26_cell30_20261103/runs改名保存，避免命中已有结果',
        'python portal_routes_20261031/round26_cell30.py run','```','',
        '训练源文件的prepare用于已有完整工作区；独立发布包直接用prepared运行。未提交、未更改门户最终文件。']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('VERIFIED26',count,'models',modelcount,'selected',None if selected is None else selected['name'],flush=True)

if __name__=='__main__':main()
