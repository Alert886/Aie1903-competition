"""Select and export one explicitly MAE/RMSE-only Grid273 candidate."""
from round24_dual import *
import copy,platform,scipy

def main():
    d=Data();aa=inputs();parent=parents(d);screen=read(OUT/'screen.json')
    assert screen['complete'] and len(screen['rows'])==len(CONFIGS)==18
    checked=0;rows=[]
    for row in screen['rows']:
        ps={}
        for rec in row['records']:
            o=rec['origin'];a=aa[o];b=a['mae'];r=a['rmse'];p=np.load(OUT/'runs'/row['name']/f'prediction_{o}.npy');ps[o]=p
            if row['kind']=='fixed':replay=(1-row['weight'])*b+row['weight']*r
            elif row['kind']=='peak':
                w=row['weight']/(1+(row['threshold']/np.maximum(b,1))**2);replay=(1-w)*b+w*r
            elif 'coefficients' in rec:
                coeff=np.array(rec['coefficients']);assert (coeff[:,:3]>=-1e-8).all() and (coeff[:,:3]<=1.0000001).all()
                if row['scale']:assert (abs(coeff[:,3:])<=1.0000001).all()
                replay=infer(a,parent,coeff,row['scale'])
                for f in rec['fits']:assert f['last_label']<o and f['ratios'][0]<=1.0020001 and f['ratios'][1]<=1.0000001
            else:replay=b
            np.testing.assert_array_equal(p,replay)
            assert p.shape==(289,273) and np.isfinite(p).all() and p.min()>=0
            assert (p>=.98*np.minimum(b,r)-1e-7).all() and (p<=1.02*np.maximum(b,r)+1e-7).all()
            checked+=1
        fresh=assess(d,aa,ps);assert fresh=={k:row[k] for k in fresh};rows.append(row)
    # Causal new-layer fitting and held-out parent labels.
    o=1008;other=copy.deepcopy(d);other.values[o:]=1e12
    pack=mature(d,aa,o);pack2=mature(other,aa,o)
    for k in pack:np.testing.assert_array_equal(pack[k],pack2[k])
    co=[];co2=[]
    for group in range(5):
        b1,i1=fit(pack,parent%5!=group,True,.0005);b2,i2=fit(pack2,parent%5!=group,True,.0005)
        np.testing.assert_array_equal(b1,b2);assert i1==i2;co.append(b1);co2.append(b2)
    np.testing.assert_array_equal(infer(aa[o],parent,np.array(co),True),infer(aa[o],parent,np.array(co2),True))
    changed={k:v.copy() for k,v in pack.items()};changed['y'][:,parent%5==0]=1e12
    own,_=fit(changed,parent%5!=0,True,.0005);np.testing.assert_array_equal(own,co[0])
    # Independently recompute the weighted loss and check the new nonlinear derivative.
    f=objective(pack,np.ones(273,dtype=bool),True);beta=np.array([.1,.2,.3,-.2,.1,.3])
    p=forward(pack['b'],pack['r'],gates(pack['b']),beta,True);y=pack['y'];b=pack['b']
    _,ix,count=np.unique(pack['times'],return_inverse=True,return_counts=True);w=np.broadcast_to(1/count[ix,None],b.shape);den=w.sum()
    expected=np.array([(w*abs(p-y)).sum()/(w*abs(b-y)).sum(),np.sqrt((w*(p-y)**2).sum()/(w*(b-y)**2).sum())])
    np.testing.assert_allclose(f(beta)[0],expected,rtol=1e-12)
    analytic=f(beta)[1].copy();numeric=np.zeros_like(analytic)
    for j in range(6):
        e=np.zeros(6);e[j]=1e-5;numeric[:,j]=(f(beta+e)[0]-f(beta-e)[0])/2e-5
    np.testing.assert_allclose(analytic,numeric,rtol=1e-3,atol=2e-7)
    pool=[r for r in rows if r['vs_round16']['qualifies']];assert pool
    best=max(pool,key=lambda r:r['vs_round16']['gain_percent'])
    final=np.load(OUT/'runs'/best['name']/'prediction_1728.npy')
    file=OUT/'submissions/grid273_MAE_RMSE_ROUND24.csv';file.parent.mkdir(exist_ok=True);csv(d,final,file)
    tab=pd.read_csv(file);assert tab.shape==(289,274) and tab.columns.tolist()==['timestamp',*d.columns]
    assert pd.DatetimeIndex(pd.to_datetime(tab.timestamp)).equals(d.timestamps[1728:])
    pp=tab[d.columns].to_numpy();assert np.isfinite(pp).all() and pp.min()>=0
    np.testing.assert_allclose(pp,final,rtol=1e-12,atol=1e-6)
    means=lambda key:{k:float(np.mean([metrics(d.values[o:o+289],aa[o][key])[k] for o in ORIGINS])) for k in KEYS}
    refs=means('ref');old=means('mae')
    write(OUT/'selection.json',dict(selected=best,round16_mean=refs,previous_mae_mean=old,csv=file.name,sha256=sha(file),
        target_metrics=KEYS[:2],other_metrics_used_for_selection=False,exposed_history=True,automatic_submission=False))
    write(OUT/'verification.json',dict(predictions_replayed=checked,future_label_mutation=True,new_layer_parent_isolation=True,
        weighted_loss_independent_check=True,analytic_gradient_checked=True,max_gradient_error=float(abs(analytic-numeric).max()),
        csv_shape=list(tab.shape),csv_timestamps_and_order=True,csv_finite_nonnegative=True,csv_prediction_roundtrip=True,
        python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,source=sha(__file__)))
    (OUT/'requirements.cpu.txt').write_text(f'numpy=={np.__version__}\npandas=={pd.__version__}\nscipy=={scipy.__version__}\n',encoding='utf-8')
    lines=['# Round24：MAE / RMSE 双指标专项','',f'交付：[grid273_MAE_RMSE_ROUND24.csv](submissions/{file.name})。选择 **{best["name"]}**，没有自动提交。',
        '', '本轮按用户最新要求暂时不保护其他三项。此文件是双指标专项，不替换五指标综合方案；全部成绩来自重复使用的历史六折，不是官网跑分。',
        '', '|指标|Round16历史均值|本文件历史均值|按折平均相对改善|','|---|---:|---:|---:|']
    for k in KEYS:lines.append(f'|{k}|{refs[k]:.6f}|{best["mean_metrics"][k]:.6f}|{best["vs_round16"]["metric_gains"][k]:+.6f}%|')
    c=best['vs_round16'];prior=best['vs_previous_mae']
    lines += ['',f'双指标等权平均相对改善{c["gain_percent"]:.6f}%，{c["fold_wins"]}/6区间双指标平均改善。通过删任一折两项均值仍改善的敏感性检查。该检查不是独立测试。',
        '',f'相对之前MAE专项：MAE变化（正为改善）{prior["metric_gains"]["MAE"]:+.6f}%，RMSE {prior["metric_gains"]["RMSE"]:+.6f}%；双指标平均改善{prior["gain_percent"]:+.6f}%。不把二者的取舍描述为每项同时超过所有旧专项。']
    if best['kind']=='peak':lines += ['',f'方法：以冻结MAE专家为主，给大预测流量增加RMSE专家比例；最大权重{best["weight"]}，平滑尺度{best["threshold"]:g}。小流量权重趋近0，大流量权重趋近最大值。无需新下载或训练基础模型。']
    elif best['kind']=='fixed':lines += ['',f'方法：冻结MAE/RMSE专家直接凸组合，RMSE专家权重{best["weight"]}。']
    else:lines += ['', '方法：按预测流量学习三个共享混合比例；只用已成熟标签，新层排除目标父小区标签；冻结专家并未重新按组训练。见保存系数。']
    lines += ['', '## 全部18个配置','', '|配置|双指标平均改善|MAE改善|RMSE改善|改善区间|通过选型条件|','|---|---:|---:|---:|---:|---|']
    for r in rows:
        c=r['vs_round16'];lines.append(f'|{r["name"]}|{c["gain_percent"]:+.6f}%|{c["metric_gains"]["MAE"]:+.6f}%|{c["metric_gains"]["RMSE"]:+.6f}%|{c["fold_wins"]}/6|{c["qualifies"]}|')
    lines += ['', '## 复现与检查','',f'重放{checked}份预测；新层未来标签隔离、父小区标签隔离、双指标加权损失、解析梯度检查通过。CSV为289行、timestamp加273列，时间、列序、非负有限及保存恢复一致。',
        f'固定18配置；记录计算时间合计{sum(r["seconds"] for r in rows):.2f}秒，CPU。没有新增基础模型训练、未使用隐藏标签；随机种子登记42，拟合无随机采样。',
        '', '输入是冻结Round17 MAE/RMSE专家和Round16参考，发布包包含全部所需预测与公开数据。安装requirements.cpu.txt后，在解压根目录：','', '```text',
        'python portal_routes_20261031/round24_dual.py','python portal_routes_20261031/round24_report.py','```','',
        '已有结果会跳过训练；从头复现请先将round24_dual_20261103/runs改名保存。只核对及导出运行report。']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('SELECTED24',best['name'],best['mean_metrics'],'CSV',str(file),'sha256',sha(file),flush=True)

if __name__=='__main__':main()
