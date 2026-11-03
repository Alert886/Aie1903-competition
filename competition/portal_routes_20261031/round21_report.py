"""Replay Round21, check causal/cross-parent isolation, report rejected methods."""
from round21_shared import *
from common import csv
import copy,platform,scipy

def main():
    d=Data();aa={o:load(o) for o in ALL};parent=parents(d)
    screen=read(OUT/'screen.json');assert screen['complete'] and len(screen['rows'])==12
    rows=[];checked=0;shape_cache={}
    for row in screen['rows']:
        ps={};folder=OUT/'runs'/row['name']
        for rec in row['records']:
            o=rec['origin'];b=aa[o]['b'];p=np.load(folder/f'prediction_{o}.npy');ps[o]=p
            if row['kind']!='crossparent':
                key=(o,row['kind'],row['size'])
                if key not in shape_cache:shape_cache[key]=shape(d,o,b,row['kind'],row['size'],parent)
                replay=b+project(b,row['weight']*shape_cache[key],.05,0)
                np.testing.assert_allclose(p.sum(0),b.sum(0),rtol=1e-11)
            elif 'coefficients' in rec:
                replay,scale=predict_calibration(d,o,aa[o],parent,row['cap'],row['weight'],np.array(rec['coefficients']))
                assert scale==rec['volume_scale'] and rec['last_label']<o
                assert abs((p-b).sum())/b.sum()<=.0020000001
            else:replay=b
            np.testing.assert_allclose(p,replay,rtol=1e-12,atol=1e-8)
            assert p.shape==(289,273) and np.isfinite(p).all() and p.min()>=0
            assert np.max(abs(p-b)/np.maximum(b,1))<=.050000001
            checked+=1
        fresh=assess(ps,aa)
        for k in KEYS:np.testing.assert_allclose(fresh['mean_metrics'][k],row['mean_metrics'][k],rtol=1e-12)
        assert fresh['qualifies']==row['qualifies']
        rows.append(row)
    # End-to-end mutation of all unknown labels for the new layer, frozen forecasts fixed.
    o=1008;other=copy.deepcopy(d);other.values[o:]=1e12
    for kind,size in [('peer',8),('spectral',6)]:
        np.testing.assert_array_equal(shape(d,o,aa[o]['b'],kind,size,parent),shape(other,o,aa[o]['b'],kind,size,parent))
    pack=mature(d,aa,o);pack2=mature(other,aa,o)
    for k in pack:np.testing.assert_array_equal(pack[k],pack2[k])
    coeff=[];coeff2=[]
    for g in range(5):
        train=parent%5!=g;b1,_=fit_group(pack,train,.05);b2,_=fit_group(pack2,train,.05)
        np.testing.assert_array_equal(b1,b2);coeff.append(b1);coeff2.append(b2)
    p1,_=predict_calibration(d,o,aa[o],parent,.05,1,np.array(coeff))
    p2,_=predict_calibration(other,o,aa[o],parent,.05,1,np.array(coeff2))
    np.testing.assert_array_equal(p1,p2)
    # Own held-out parent's outcomes cannot enter that group's fit.
    changed={k:v.copy() for k,v in pack.items()};changed['y'][:,parent%5==0]=1e12
    beta,_=fit_group(changed,parent%5!=0,.05)
    np.testing.assert_array_equal(beta,coeff[0])
    # The five losses have the same convention as the common scorer.
    yy=pack['y'];bb=pack['b'];zz=.05*bb[...,None]*(pack['bins'][...,None]==np.arange(6))
    bbeta=np.linspace(-.1,.1,6);risk=risk_function(yy,bb,zz,np.ones_like(yy))
    rr=risk(bbeta)[0];pred=np.maximum(bb+zz@bbeta,1)
    np.testing.assert_allclose(rr,[metrics(yy,pred)[k]/metrics(yy,bb)[k] for k in KEYS],rtol=1e-12)
    # Diagnostics only: not fed into training or a second search.
    structure=[]
    for o in ALL:
        h,_,_=standard(d,o);sing=np.linalg.svd(h,compute_uv=False)
        z=h[-288:]-h[-288:].mean(0);z/=np.maximum(np.sqrt((z*z).sum(0)),1e-12)
        sim=z.T@z;sim[parent[:,None]==parent[None,:]]=-np.inf
        top=np.sort(sim,axis=1)[:,-8:]
        structure.append(dict(origin=o,rank2_variance=float((sing[:2]**2).sum()/(sing**2).sum()),
            rank6_variance=float((sing[:6]**2).sum()/(sing**2).sum()),median_top8_correlation=float(np.median(top))))
    bins_diag=[]
    row=next(r for r in rows if r['name']=='crossparent_c0.05_w1.0')
    for lo,hi in [(0,1e4),(1e4,1e5),(1e5,1e30)]:
        e0=e1=s0=s1=0.;count=0
        for o in ORIGINS:
            y=d.values[o:o+289];b=aa[o]['b'];p=np.load(OUT/'runs'/row['name']/f'prediction_{o}.npy');m=(y>=lo)&(y<hi)
            e0+=abs(b-y)[m].sum();e1+=abs(p-y)[m].sum();s0+=((b-y)**2)[m].sum();s1+=((p-y)**2)[m].sum();count+=int(m.sum())
        bins_diag.append(dict(true_flow_from=lo,true_flow_to=hi,count=count,absolute_error_gain_percent=float(100*(1-e1/e0)),squared_error_gain_percent=float(100*(1-s1/s0))))
    accepted=[r for r in rows if r['qualifies']]
    selected=max(accepted,key=lambda r:r['comparison']['gain_percent']) if accepted else None
    candidate=None
    if selected:
        target=OUT/'submissions/grid273_FULL_FUSION_ROUND21.csv';target.parent.mkdir(exist_ok=True)
        csv(d,np.load(OUT/'runs'/selected['name']/'prediction_1728.npy'),target)
        tab=pd.read_csv(target);assert tab.shape==(289,274) and tab.columns.tolist()==['timestamp',*d.columns]
        assert np.isfinite(tab[d.columns].to_numpy()).all() and (tab[d.columns]>=0).all().all();candidate=target.name
    write(OUT/'verification.json',dict(saved_predictions_replayed=checked,future_label_mutation=True,cross_parent_label_isolation=True,
        loss_metrics_equal=True,source=sha(__file__),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__))
    write(OUT/'diagnostics.json',dict(structure=structure,calibration_true_flow_bins=bins_diag,diagnostics_not_used_to_select=True,overlapping_intervals=True))
    write(OUT/'comparison.json',dict(rows=rows,selected=selected,candidate=candidate,automatic_submission=False,exposed_history=True))
    (OUT/'requirements.cpu.txt').write_text(f'numpy=={np.__version__}\npandas=={pd.__version__}\nscipy=={scipy.__version__}\n',encoding='utf-8')
    lines=['# Round21：共享结构与跨小区校准','',
      '本轮固定测试12个配置；只使用已有公开训练数据与冻结Round16预测，未调用GPU、未提交门户。所有历史折已多次用于选型，下面是历史回测，不是独立泛化成绩。',
      '', '|配置|五指标平均相对改善|改善指标|改善区间|删折稳定|晋级|','|---|---:|---:|---:|---|---|']
    for r in rows:
        c=r['comparison'];lines.append(f'|{r["name"]}|{c["gain_percent"]:+.6f}%|{c["metric_wins"]}/5|{c["fold_wins"]}/6|{r["stable"]}|{r["qualifies"]}|')
    lines+=['','## 结论与瓶颈','',
      ('有候选通过历史条件，见comparison.json；尚未经官方验证。' if selected else '**没有满足至少四项改善的候选，本轮不导出新的推荐CSV，也不替换现有方案。**'),
      '', '1. 跨小区六档校准在四个可校准区间都降低综合相对误差，但三个百分比指标与MAE/RMSE仍存在冲突。排除目标父小区、强正则后仍未出现第四项收益，说明这一粗粒度共享修正不足以兼顾绝对误差。不是单纯把门控网络变大就能解决。',
      '2. 相似网格共享形状以及低秩去噪均未达标；加强共享多数更差。这些实验不支持把全部网格进一步拉向统一形状。不能由此推断所有跨网格模型无效。',
      '3. 原因仍可能同时包括短历史、异质网格的峰值差异和目标函数冲突。当前证据不能将官方退步全部归因于某一项，也不能证明过拟合已被消除。',
      '4. 本轮按事先固定的12个配置结束，没有增加搜索来追逐一个微小最优。维持官方Round16对照，Round18仅为历史候选；此前Round19官方只改善三项。',
      '', '### 跨父小区校准 c0.05 / w1.0 的五项对照','', '|指标|相对Round16改善（正数更好）|','|---|---:|']
    for k,v in row['comparison']['metric_gains'].items():lines.append(f'|{k}|{v:+.6f}%|')
    lines+=['','详细真值分层误差与历史共同方差见diagnostics.json，仅用于解释，不参与拟合或追加选型。六折有重叠，删折检查只属于敏感性分析。',
      '', '## 复现','', '安装requirements.cpu.txt；解压发布包后在其根目录执行：','', '```text',
      'python portal_routes_20261031/round21_shared.py','python portal_routes_20261031/round21_report.py','```','',
      '已有结果会跳过训练；要从头运行，请将round21_shared_20261103/runs改名保存，再执行上述两条命令。只复核结果运行report即可。依赖冻结的round20_robust_20261103/prepared和Round18对照预测，发布包包含这些数据。',
      '',f'已重放{checked}个预测；检查起点后真值修改不影响新层拟合和预测、目标父小区标签隔离、五指标一致、保存恢复、形状非负及修正上限。固定拟合无随机采样，登记种子42。新增层通过不代表此前全部模型和历史选择过程均无偏。',
      '',f'本轮12配置记录的计算时间合计{sum(r["seconds"] for r in rows):.2f}秒，CPU；不含报告检查。']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('VERIFIED21',checked,'selected',None if selected is None else selected['name'],flush=True)

if __name__=='__main__':main()
