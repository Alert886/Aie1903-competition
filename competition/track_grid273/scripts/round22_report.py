"""Verify protected calibration and diagnose remaining conditional-error conflicts."""
from round22_protected import *
from common import csv
import copy,platform,scipy

def main():
    d=Data();aa=inputs();parent=parents(d);screen=read(OUT/'screen.json')
    assert screen['complete'] and len(screen['rows'])==len(CONFIGS)==12
    hist={o:history_upper(d,o) for o in ALL}
    risks={mode:{o:risk_level(d,o,a,mode,hist[o]) for o,a in aa.items()} for mode in ['point','upper']}
    zz={mode:{o:basis(a,risks[mode][o]) for o,a in aa.items()} for mode in risks}
    checked=0;rows=[]
    for row in screen['rows']:
        ps={}
        for rec in row['records']:
            o=rec['origin'];a=aa[o];b=a['b'];p=np.load(OUT/'runs'/row['name']/f'prediction_{o}.npy');ps[o]=p
            if row['kind']=='low':
                delta=(a['r21']-b)*protection(risks[row['risk']][o])*row['weight']
                replay=np.maximum(b+rec['volume_scale']*delta,1)
                high=risks[row['risk']][o]>=1e5;np.testing.assert_array_equal(p[high],b[high])
                bound=.05
            elif 'coefficients' in rec:
                coeff=np.array(rec['coefficients']);assert coeff.min()>=-1e-8 and (coeff.sum(1)<=1.0000001).all()
                replay,scale=predict(a,zz[row['risk']][o],o,parent,coeff,row['weight'])
                assert scale==rec['volume_scale']
                for info in rec['fits']:
                    assert info['last_label']<o
                    assert (np.array(info['ratios'])<=np.array(info['limits'])+1e-7).all()
                bound=.025
            else:replay=b;bound=.025
            np.testing.assert_allclose(p,replay,rtol=1e-12,atol=1e-8)
            assert p.shape==(289,273) and np.isfinite(p).all() and p.min()>=0
            assert np.max(abs(p-b)/np.maximum(b,1))<=bound+1e-7
            assert abs((p-b).sum())<=.0020001*b.sum()+p.size
            checked+=1
        fresh=assess(ps,aa);sub=strata(d,aa,ps)
        for k in KEYS:np.testing.assert_allclose(fresh['mean_metrics'][k],row['mean_metrics'][k],rtol=1e-12)
        assert sub==row['strata'] and fresh['qualifies']==row['qualifies']
        rows.append(row)
    # Changing every unavailable label cannot alter any new-layer calculation.
    o=1008;other=copy.deepcopy(d);other.values[o:]=1e12
    h2=history_upper(other,o);np.testing.assert_array_equal(hist[o],h2)
    np.testing.assert_array_equal(hist[o][0],hist[o][-1])
    zz2={s:basis(aa[s],risk_level(other,s,aa[s],'upper')) for s in ALL if s<=o}
    for s in zz2:np.testing.assert_array_equal(zz['upper'][s],zz2[s])
    pack=mature(d,aa,zz['upper'],o);pack2=mature(other,aa,zz2,o)
    for k in pack:np.testing.assert_array_equal(pack[k],pack2[k])
    co=[];co2=[]
    for g in range(5):
        beta,info=fit_group(pack,parent%5!=g,.002);beta2,info2=fit_group(pack2,parent%5!=g,.002)
        np.testing.assert_array_equal(beta,beta2);assert info==info2;co.append(beta);co2.append(beta2)
    p1,_=predict(aa[o],zz['upper'][o],o,parent,np.array(co),1.)
    p2,_=predict(aa[o],zz2[o],o,parent,np.array(co2),1.)
    np.testing.assert_array_equal(p1,p2)
    changed={k:v.copy() for k,v in pack.items()};changed['y'][:,parent%5==0]=1e12
    own,_=fit_group(changed,parent%5!=0,.002);np.testing.assert_array_equal(own,co[0])
    y,b,z=[pack[k] for k in ['y','b','z']];beta=np.array([.1,.2,.1,.1]);p=np.maximum(b+z@beta,1)
    for mask in [np.ones_like(y,dtype=bool),y>=1e5]:
        f=risk_function(y,b,z,mask.astype(float));ref=metrics(y[mask],b[mask]);test=metrics(y[mask],p[mask])
        np.testing.assert_allclose(f(beta)[0],[test[k]/ref[k] for k in KEYS],rtol=1e-12)
    # Prefix-local own-grid statistics do not mix target parents into other groups.
    altered=copy.deepcopy(d);altered.values[:o,parent%5==0]=1e12
    np.testing.assert_array_equal(history_upper(altered,o)[:,parent%5!=0],hist[o][:,parent%5!=0])
    risk_diag=[]
    for mode in risks:
        counts=np.zeros(4,dtype='int64')
        for o in ORIGINS:
            if o<864:continue
            y=d.values[o:o+289];active=np.broadcast_to(support(o)[:,None],y.shape)
            actual=(y>=1e5)&active;low=(y<1e4)&active;exposed=risks[mode][o]<1e5
            counts+=np.array([actual.sum(),(actual&exposed).sum(),low.sum(),(low&~exposed).sum()])
        risk_diag.append(dict(mode=mode,high_count=int(counts[0]),high_exposed_count=int(counts[1]),
            high_exposed_percent=float(100*counts[1]/counts[0]),low_count=int(counts[2]),low_frozen_count=int(counts[3]),
            low_frozen_percent=float(100*counts[3]/counts[2])))
    # Explain a preregistered representative; no follow-up tuning from these strata.
    representative=next(r for r in rows if r['name']=='joint_point_l20.002_w1.0')
    details=[]
    for lo,hi in [(0,1e4),(1e4,1e5),(1e5,1e6),(1e6,np.inf)]:
        ss=[];refs=[];counts=[]
        for o in ORIGINS:
            y=d.values[o:o+289];b=aa[o]['b'];p=np.load(OUT/'runs'/representative['name']/f'prediction_{o}.npy')
            m=(y>=lo)&(y<hi);ss.append(metrics(y[m],p[m]));refs.append(metrics(y[m],b[m]));counts.append(int(m.sum()))
        details.append(dict(lower=lo,upper=hi if np.isfinite(hi) else None,counts=counts,
            metric_gains={k:float(100*(1-np.mean([s[k]/r[k] for s,r in zip(ss,refs)]))) for k in ['MAE','RMSE','MAPE']}))
    accepted=[r for r in rows if r['promoted']];selected=max(accepted,key=lambda r:r['comparison']['gain_percent']) if accepted else None
    candidate=None
    if selected:
        file=OUT/'submissions/grid273_FULL_FUSION_ROUND22.csv';file.parent.mkdir(exist_ok=True)
        csv(d,np.load(OUT/'runs'/selected['name']/'prediction_1728.npy'),file)
        tab=pd.read_csv(file);assert tab.shape==(289,274) and tab.columns.tolist()==['timestamp',*d.columns]
        assert np.isfinite(tab[d.columns].to_numpy()).all() and (tab[d.columns]>=0).all().all();candidate=file.name
    write(OUT/'comparison.json',dict(rows=rows,selected=selected,candidate=candidate,automatic_submission=False,exposed_history=True))
    write(OUT/'diagnostics.json',dict(risk_proxy=risk_diag,representative=representative['name'],flow_strata=details,
        diagnostic_only=True,forecast_events_include_overlapping_timestamps=True,hidden_labels_used=False))
    write(OUT/'verification.json',dict(predictions_replayed=checked,future_label_mutation=True,cross_parent_label_isolation=True,
        prefix_locality=True,step289_history_phase=True,whole_and_peak_losses_match_metrics=True,python=platform.python_version(),
        numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,source=sha(__file__)))
    (OUT/'requirements.cpu.txt').write_text(f'numpy=={np.__version__}\npandas=={pd.__version__}\nscipy=={scipy.__version__}\n',encoding='utf-8')
    lines=['# Round22：保护高流量，再修正低流量','',
        '**本轮12个配置全部完成，未提交门户。**所有结果仍为重复使用、部分重叠的历史回测；不声称新的独立测试。',
        '',('存在通过本轮验收的候选，见comparison.json；尚未官方验证。' if selected else '**没有达到至少四项指标改善的候选，不发布新推荐CSV，不替换原有方案。**'),
        '', '## 得到了什么','',
        '联合分工模型首次在这两轮共享校准试验中同时保住真实高流量MAE/RMSE，并降低低流量MAE/MAPE。仍未保住两个Masked指标，所以只改善总体三项。仅冻结预测高流量区域则不够：真实高流量可能被预测成低流量。训练期的高流量约束也不是未来保证。',
        '', '代表配置 joint_point_l20.002_w1.0，相对Round16（正数为改善）：','', '|总体指标|相对改善|','|---|---:|']
    for k,v in representative['comparison']['metric_gains'].items():lines.append(f'|{k}|{v:+.6f}%|')
    lines+=['',f'五项相对误差平均下降{representative["comparison"]["gain_percent"]:.6f}%，4/6区间改善、2个早期区间原样。相对Round18平均改善{representative["vs_round18"]["gain_percent"]:.6f}%，改善{representative["vs_round18"]["metric_wins"]}/5项；不能把它视为对当前历史候选的全面升级。',
        '', '|真实流量范围|MAE改善|RMSE改善|MAPE改善|','|---|---:|---:|---:|']
    for item in details:
        label=f'{item["lower"]:g}—'+(f'{item["upper"]:g}' if item['upper'] is not None else '∞')
        vals=item['metric_gains'];lines.append(f'|{label}|{vals["MAE"]:+.6f}%|{vals["RMSE"]:+.6f}%|{vals["MAPE"]:+.6f}%|')
    lines+=['', '**解释边界：**上述真实流量分组只用于诊断，不用于未来预测。高流量总体MAE/RMSE与Masked@1e5可以一升一降，因为前两项更看重大流量误差，后者看每个高流量样本的相对误差。低流量的MAE、MAPE下降，也不代表低流量RMSE同步下降。',
        '', '## 风险门诊断','', '|风险代理|真实高流量仍可被低流量修正的比例|真实低流量被冻结比例|','|---|---:|---:|']
    for r in risk_diag:lines.append(f'|{r["mode"]}|{r["high_exposed_percent"]:.3f}%|{r["low_frozen_percent"]:.3f}%|')
    lines+=['','统计只覆盖可调整的后四折，按预测事件计数，重叠时刻未被假定为独立样本。upper加入Toto q90及前缀历史同钟点q90；更保守会同时冻结更多真正的低流量点，削弱修正能力。q90只是风险代理，未经独立校准，不能解读为90%覆盖保证。',
        '', '## 固定12配置全表','', '|配置|总体平均改善|改善指标|改善区间|高低分工目标|删折稳定|晋级|','|---|---:|---:|---:|---|---|---|']
    for r in rows:
        c=r['comparison'];lines.append(f'|{r["name"]}|{c["gain_percent"]:+.6f}%|{c["metric_wins"]}/5|{c["fold_wins"]}/6|{r["flow_target_met"]}|{r["stable"]}|{r["promoted"]}|')
    lines+=['', '## 防过拟合与复现','',
        '- 预先固定12配置，不追加试权重；只用其他父小区成熟误差训练4个共享系数，重叠时刻反向重复数加权，强收缩、限幅和训练风险约束。',
        '- 保留删去任一折的敏感性要求；它不是独立验证。此前基础专家及这些区间已被多轮研究，新层的因果检查不能消除所有选择偏差。',
        f'- 重放{checked}份预测；新层未来标签修改、目标父小区标签隔离、历史统计按列局部性、第289步历史相位、总体/高流量损失一致检查通过。',
        f'- 12配置执行记录时间合计{sum(r["seconds"] for r in rows):.2f}秒，CPU；不含特征预计算和报告检查。复用既有专家，本轮未消耗GPU。',
        '', '发布包包含所需公开数据、冻结预测与完整结果。安装requirements.cpu.txt后，在解压根目录运行：','', '```text',
        'python portal_routes_20261031/round22_protected.py','python portal_routes_20261031/round22_report.py','```','',
        '已有结果会跳过训练；从头复现请先将round22_protected_20261103/runs改名保存。只核对已保存结果可直接运行report。没有随机采样；登记种子42。',
        '', '## 下一步证据指向','',
        '如果继续研究，应关注中等流量以及高流量区内部的相对误差分配，尤其“保住大峰值”与“保住接近阈值的样本”之间的区别；不能继续把所有问题归结为低流量或仅靠提高模型容量。本轮没有据此追加调参，也没有把诊断阈值当成未来真值路由。']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('VERIFIED22',checked,'selected',None if selected is None else selected['name'],flush=True)

if __name__=='__main__':main()
