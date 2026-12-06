"""Replay mid-flow repair and assess transfer without a second search."""
from round23_middle import *
from common import csv
import copy,platform,scipy

def main():
    d=Data();aa=inputs();parent=parents(d);screen=read(OUT/'screen.json')
    assert screen['complete'] and len(screen['rows'])==len(CONFIGS)==8
    zz={gate:{o:basis(a,gate) for o,a in aa.items()} for gate in ['point','quantiles']}
    rows=[];checked=0
    for row in screen['rows']:
        ps={}
        for rec in row['records']:
            o=rec['origin'];a=aa[o];b=a['b'];p=np.load(OUT/'runs'/row['name']/f'prediction_{o}.npy');ps[o]=p
            if 'coefficients' in rec:
                coeff=np.array(rec['coefficients']);assert coeff.min()>=-1e-8 and (coeff.sum(1)<=1.0000001).all()
                replay,scale=predict(a,zz[row['gate']][o],o,parent,coeff);assert scale==rec['volume_scale']
                for info in rec['fits']:
                    assert info['last_label']<o and (np.array(info['ratios'])<=np.array(info['limits'])+1e-7).all()
            else:replay=b
            np.testing.assert_allclose(p,replay,rtol=1e-12,atol=1e-8)
            assert p.shape==(289,273) and np.isfinite(p).all() and p.min()>=0
            assert np.max(abs(p-b)/np.maximum(b,1))<=.0200001
            assert abs((p-b).sum())<=.0020001*b.sum()+p.size
            if row['gate']=='point':
                frozen=(b<=1e4)|(b>=1e6);np.testing.assert_array_equal(p[frozen],b[frozen])
            checked+=1
        fresh=score(d,aa,ps);assert fresh=={k:row[k] for k in fresh}
        rows.append(row)
    # Only the new layer is under test; frozen upstream models are not refitted.
    o=1008;other=copy.deepcopy(d);other.values[o:]=1e12
    pack=mature(d,aa,zz['quantiles'],o);pack2=mature(other,aa,zz['quantiles'],o)
    for k in pack:np.testing.assert_array_equal(pack[k],pack2[k])
    co=[];co2=[]
    for g in range(5):
        beta,info=fit_group(pack,parent%5!=g,'all',.002);beta2,info2=fit_group(pack2,parent%5!=g,'all',.002)
        np.testing.assert_array_equal(beta,beta2);assert info==info2;co.append(beta);co2.append(beta2)
    p1,_=predict(aa[o],zz['quantiles'][o],o,parent,np.array(co));p2,_=predict(aa[o],zz['quantiles'][o],o,parent,np.array(co2))
    np.testing.assert_array_equal(p1,p2)
    changed={k:v.copy() for k,v in pack.items()};changed['y'][:,parent%5==0]=1e12
    own,_=fit_group(changed,parent%5!=0,'all',.002);np.testing.assert_array_equal(own,co[0])
    y,b,z=[pack[k] for k in ['y','b','z']];beta=np.arange(1,9)*.01;p=np.maximum(b+z@beta,1)
    selectors=[(np.ones_like(y,dtype=bool),[0,1,2,3,4]),(y<1e4,[0,2]),(y>=1e6,[0,1]),
        ((y>=1e4)&(y<1e5),[2]),((y>=1e5)&(y<1e6),[2])]
    max_gradient_error=0.
    for mask,ids in selectors:
        f=metric_risk(y,b,z,mask.astype(float),ids);ref=metrics(y[mask],b[mask]);test=metrics(y[mask],p[mask])
        np.testing.assert_allclose(f(beta)[0],[test[KEYS[k]]/ref[KEYS[k]] for k in ids],rtol=1e-12)
        analytic=f(beta)[1].copy();numeric=np.zeros_like(analytic)
        for j in range(8):
            step=np.zeros(8);step[j]=1e-5;numeric[:,j]=(f(beta+step)[0]-f(beta-step)[0])/(2e-5)
        np.testing.assert_allclose(analytic,numeric,rtol=1e-3,atol=2e-7)
        max_gradient_error=max(max_gradient_error,float(abs(analytic-numeric).max()))
    lo,hi=gate_values(np.array([0.,1e4,1e5,1e6,1e8]));assert (lo>=0).all() and (hi>=0).all()
    np.testing.assert_array_equal((lo+hi)[[0,1,3,4]],np.zeros(4));assert abs(lo[2]+hi[2]-1)<1e-12
    # Diagnose routing error by historical outcomes; never feed these labels to gates.
    routing=[]
    for mode in ['point','median']:
        matrix=np.zeros((4,4),dtype='int64')
        for o in ORIGINS:
            if o<864:continue
            y=d.values[o:o+289];active=np.broadcast_to(support(o)[:,None],y.shape)
            proxy=aa[o]['b'] if mode=='point' else aa[o]['q'][4]
            truth=np.digitize(y,[1e4,1e5,1e6]);pred=np.digitize(proxy,[1e4,1e5,1e6])
            matrix+=np.bincount((4*truth+pred)[active],minlength=16).reshape(4,4)
        routing.append(dict(mode=mode,counts=matrix.tolist(),row_percent=(100*matrix/matrix.sum(1,keepdims=True)).tolist()))
    accepted=[r for r in rows if r['promoted']]
    selected=max(accepted,key=lambda r:r['vs_round22']['comparison']['gain_percent']) if accepted else None
    representative=selected or max(rows,key=lambda r:r['vs_round22']['comparison']['gain_percent'])
    candidate=None
    if selected:
        path=OUT/'submissions/grid273_FULL_FUSION_ROUND23.csv';path.parent.mkdir(exist_ok=True)
        csv(d,np.load(OUT/'runs'/selected['name']/'prediction_1728.npy'),path);tab=pd.read_csv(path)
        assert tab.shape==(289,274) and tab.columns.tolist()==['timestamp',*d.columns]
        assert np.isfinite(tab[d.columns].to_numpy()).all() and (tab[d.columns]>=0).all().all();candidate=path.name
    write(OUT/'comparison.json',dict(rows=rows,selected=selected,candidate=candidate,automatic_submission=False,exposed_history=True))
    solver=[]
    for row in rows:
        fits=[f for rec in row['records'] for f in rec.get('fits',[])]
        solver.append(dict(name=row['name'],fits=len(fits),accepted=sum(f['accepted'] for f in fits),
            solver_failed=sum(not f['success'] for f in fits),
            successful_but_rejected=sum(f['success'] and not f['accepted'] for f in fits)))
    write(OUT/'diagnostics.json',dict(routing=routing,solver=solver,bin_edges=[1e4,1e5,1e6],matrix_axes=['actual','predicted'],
        diagnostics_only=True,overlapping_forecast_events=True,representative=representative['name']))
    write(OUT/'verification.json',dict(predictions_replayed=checked,future_label_mutation=True,new_layer_group_label_isolation=True,
        whole_and_stratified_losses_match_metrics=True,analytic_gradient_checked=True,max_gradient_error=max_gradient_error,gate_boundaries=True,
        python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,source=sha(__file__)))
    (OUT/'requirements.cpu.txt').write_text(f'numpy=={np.__version__}\npandas=={pd.__version__}\nscipy=={scipy.__version__}\n',encoding='utf-8')
    lines=['# Round23：1万至100万流量段修复','',
        '**8个固定配置全部完成，未提交门户。**相对Round22分工分支和Round16固定对照分别评价；这些历史折反复使用且有重叠，不是独立新测试。',
        '',('有候选通过预登记验收，尚未经官方验证。' if selected else '**没有合格升级，不替换现有模型、不导出推荐CSV。**'),
        '', '## 全部结果','', '|配置|相对Round22平均改善|改善指标|改善区间|相对Round16改善指标|中段及高低保护|晋级|','|---|---:|---:|---:|---:|---|---|']
    for r in rows:
        c=r['vs_round22']['comparison'];c16=r['vs_round16']['comparison']
        lines.append(f'|{r["name"]}|{c["gain_percent"]:+.6f}%|{c["metric_wins"]}/5|{c["fold_wins"]}/6|{c16["metric_wins"]}/5|{r["flow_target_met"]}|{r["promoted"]}|')
    lines+=['',f'## 平均改善最大配置：{representative["name"]}','',
        '以下仅说明结果，不把最好的未达标结果称为合格候选。正数为误差改善。','', '|指标|相对Round22|相对Round16|','|---|---:|---:|']
    for k in KEYS:lines.append(f'|{k}|{representative["vs_round22"]["comparison"]["metric_gains"][k]:+.6f}%|{representative["vs_round16"]["comparison"]["metric_gains"][k]:+.6f}%|')
    lines+=['','|真实中间流量|MAE改善|RMSE改善|MAPE改善|','|---|---:|---:|---:|']
    for label,name in [('lower','1万—10万'),('upper','10万—100万')]:
        v=representative['middle_vs_round22'][label];lines.append(f'|{name}|{v["MAE"]:+.6f}%|{v["RMSE"]:+.6f}%|{v["MAPE"]:+.6f}%|')
    sub=representative['strata_vs_round16']
    lines+=['', '相对Round16保留的高低流量收益：','', '|分层|MAE改善|RMSE改善|MAPE改善|','|---|---:|---:|---:|']
    for label in ['low','high']:
        v=sub[label]['metric_gains'];lines.append(f'|{label}|{v["MAE"]:+.6f}%|{v["RMSE"]:+.6f}%|{v["MAPE"]:+.6f}%|')
    lines+=['', '## 路由误差诊断','',
        '行是真实流量区间、列是预测流量区间：<1万、1万—10万、10万—100万、>=100万。以下百分比按真实区间归一化；只统计后四折支持修正的预测事件，有重叠，不能视为独立样本。Toto中位数用于诊断，正式quantiles门使用全部九个分位的平滑门平均。','']
    for r in routing:
        lines += [f'### {r["mode"]}','','|真实范围|预测<1万|预测1万—10万|预测10万—100万|预测>=100万|','|---|---:|---:|---:|---:|']
        for label,values in zip(['<1万','1万—10万','10万—100万','>=100万'],r['row_percent']):
            lines.append('|'+label+'|'+'|'.join(f'{v:.2f}%' for v in values)+'|')
        lines.append('')
    missed=routing[0]['row_percent'][2][0]+routing[0]['row_percent'][2][1]
    lines += [f'当前点预测将真实10万—100万样本中的{missed:.2f}%判断为低于10万。因此，按预测值划分的“中段”不等于实际中段；在低预测值区域作修正会影响被低估的较大流量。该表支持继续研究分组可靠性，而非认为换一个阈值即可解决。','',
        '## 求解状态','', '|配置|拟合数|接受修正|数值求解失败|求解结束但未通过接受条件|','|---|---:|---:|---:|---:|']
    for s in solver:lines.append(f'|{s["name"]}|{s["fits"]}|{s["accepted"]}|{s["solver_failed"]}|{s["successful_but_rejected"]}|')
    lines += ['', '所有拒绝均回退该组原预测。求解结束但未接受，表示没有同时达到可行性与最小收益条件，不等于证明不存在更优解；数值失败不被计作训练成功。分位门all配置末期全部回退，不能把“四项均值微幅改善”当成多数区间稳定改善。','',
        '## 判读限制与防过拟合','',
        '- 两个中段的真实标签只能在历史训练损失和评价中使用，不能直接决定未来路由；预测流量分段与真实流量分段不同。',
        '- core和all只规定成熟训练数据上的保护条件，后续区间仍可能退步。不能把训练约束成立写成未来保证。',
        '- 8个固定配置、每组8个系数、强正则与限幅；本轮未加搜索凑第四项。新增层排除目标父小区标签，上游冻结模型并未重新按组训练，不声称整个系统跨组独立。',
        '- 同时要求相对Round22和Round16四项及多数区间改善，并保留删区间稳定性检查；它们仍非独立验证。',
        '', '## 复现与检查','',
        f'已重放{checked}份预测，检查新增层未来标签隔离、目标组拟合标签隔离、各流量分层损失与评分一致、解析梯度、门边界和幅度限制。',
        f'八配置记录时间合计{sum(r["seconds"] for r in rows):.2f}秒，CPU；不含报告检查及预计算。没有新增基础模型或GPU训练。',
        '', '发布包内含所需代码、公开数据、冻结预测、系数和全部实验结果。安装requirements.cpu.txt，在解压根目录运行：','', '```text',
        'python portal_routes_20261031/round23_middle.py','python portal_routes_20261031/round23_report.py','```','',
        '已有结果会跳过训练；从头运行先将round23_middle_20261103/runs改名保存；只核对结果运行report。拟合无随机采样，登记种子42。']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('VERIFIED23',checked,'selected',None if selected is None else selected['name'],flush=True)

if __name__=='__main__':main()
