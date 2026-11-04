"""Freeze, verify and replay the Round18 balanced candidate. No portal operations."""
from round18_centered import *
from round18_shape import transfer
from common import metrics,compare,qualifies,pd
import copy,platform

OUT=ROOT.parent/'round18_grid273_20261103'
NAME='time_masked_0.5_network_mape'
CSV='grid273_FULL_FUSION_ROUND18.csv'

def predict(a):
    b=a['b'];outputs=[]
    for mode,key in [('time','masked1e4'),('network','mape')]:
        z=transfer(b,a[key],mode)
        axis=0 if mode=='time' else 1
        scale=np.maximum(1,np.max(abs(z)/np.maximum(b,1),axis=axis,keepdims=True)/.25)
        outputs.append(np.maximum(b+.1*(z/scale),1))
    return .5*outputs[0]+.5*outputs[1]

def replay():
    d=Data();ps={};refs=[];scores=[];invariants=[]
    manifest=read(OUT/'selection.json')
    for o in ALL:
        path=OUT/'prepared'/f'{o}.npz'
        assert sha(path)==manifest['input_sha256'][str(o)]
        with np.load(path) as f:a={k:f[k] for k in f.files}
        p=predict(a);ps[o]=p
        np.testing.assert_array_equal(p,np.load(OUT/'predictions'/f'prediction_{o}.npy'))
        assert p.shape==(289,273) and np.isfinite(p).all() and p.min()>=1
        assert np.max(abs(p-a['b'])/a['b'])<=.02500001
        for mode,key,axis in [('time','masked1e4',0),('network','mape',1)]:
            z=transfer(a['b'],a[key],mode)
            np.testing.assert_allclose(z.sum(axis),0,atol=1e-6)
        # Rank mapping preserves each marginal, including constant-expert ties.
        rank=transfer(a['b'],a['masked1e4'],'rank')+a['b']
        np.testing.assert_allclose(np.sort(rank,axis=0),np.sort(a['b'],axis=0),atol=1e-7)
        np.testing.assert_allclose(transfer(a['b'],np.ones_like(a['b']),'rank'),0,atol=1e-7)
        if o<1728:
            scores.append(metrics(d.values[o:o+289],p));refs.append(metrics(d.values[o:o+289],a['b']))
        invariants.append(dict(origin=o,max_relative_change=float(np.max(abs(p-a['b'])/a['b'])),exact_reload=True))
    c=compare(scores,refs)
    np.testing.assert_allclose(list(c['metric_gains'].values()),list(manifest['selected']['comparison']['metric_gains'].values()),atol=1e-10)
    (OUT/'submissions').mkdir(exist_ok=True);dest=OUT/'submissions'/CSV
    csv(d,ps[1728],dest)
    assert sha(dest)==manifest['csv_sha256']
    table=pd.read_csv(dest)
    assert table.columns.tolist()==['timestamp',*d.columns] and len(table)==289
    assert pd.DatetimeIndex(pd.to_datetime(table.timestamp)).equals(d.timestamps[1728:])
    np.testing.assert_allclose(table[d.columns].to_numpy(),ps[1728],rtol=1e-12,atol=1e-8)
    write(OUT/'verification.json',dict(candidate_exact_replay=True,csv_sha256=sha(dest),csv_rows=289,
          data_hashes=d.fingerprint,input_hashes=manifest['input_sha256'],bounded_relative_change=.025,
          marginal_checks_before_output_floor=True,rank_tie_check=True,origins=invariants,
          python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,source=sha(__file__)))
    print('ROUND18_REPLAY_OK',c,flush=True)

def build():
    d=Data();aa,pp=inputs();baseline=assess({o:aa[o]['b'] for o in ALL});ref=baseline['scores']
    rows=[];checked=0
    for stem,count in [('centered',32),('shape',42),('complement',45)]:
        folder=ROOT.parent/f'round18_{stem}_20261103';screen=read(folder/'screen.json')
        assert screen['complete'] and len(screen['rows'])==count
        for row in screen['rows']:
            ps={o:np.load(folder/'runs'/row['name']/f'prediction_{o}.npy') for o in ALL}
            for p in ps.values():assert p.shape==(289,273) and np.isfinite(p).all() and p.min()>=0;checked+=1
            fresh=assess(ps)
            for key in KEYS:np.testing.assert_allclose(row['mean_metrics'][key],fresh['mean_metrics'][key],rtol=1e-12)
            raw=int(sum(fresh['mean_metrics'][k]<baseline['mean_metrics'][k] for k in KEYS))
            leave=[compare([s for j,s in enumerate(fresh['scores']) if j!=i],[s for j,s in enumerate(ref) if j!=i]) for i in range(6)]
            stable=all(z['metric_wins']>=4 and z['gain_percent']>0 for z in leave)
            rows.append(dict(name=row['name'],family=stem,**fresh,raw_metric_wins=raw,
                qualifies=qualifies(fresh['comparison'],6) and raw>=4,leave_one_interval_out=leave,stable=stable))
    eligible=[r for r in rows if r['qualifies']]
    selected=max(eligible,key=lambda r:(r['comparison']['metric_wins']==5 and r['raw_metric_wins']==5,r['stable'],r['comparison']['gain_percent']))
    assert selected['name']==NAME,(selected['name'],'Review a changed winner before publishing')
    peak=max(eligible,key=lambda r:r['comparison']['gain_percent'])
    diagnosis={}
    for task,threshold,key in [('masked1e4',1e4,KEYS[3]),('masked1e5',1e5,KEYS[4])]:
        floor_scores=[metrics(d.values[o:o+289],np.maximum(aa[o]['b'],threshold))[key] for o in ORIGINS]
        expert=np.mean([metrics(d.values[o:o+289],pp[o][task])[key] for o in ORIGINS])
        base=baseline['mean_metrics'][key];floor=float(np.mean(floor_scores))
        diagnosis[task]=dict(reference=base,floor_only=floor,specialist=float(expert),gain_share_explained_by_floor=float((base-floor)/(base-expert)))
    # Learned candidates are prefix-isolated; the exported policy uses only saved predictions.
    z={o:basis(aa[o],pp[o],o,'distribution',.25) for o in ALL}
    altered=copy.deepcopy(d);altered.values[1008:]=1e12
    pack=mature(d,aa,z,1008);other=mature(altered,aa,z,1008)
    for key in pack:np.testing.assert_array_equal(pack[key],other[key])
    assert pack['t'].max()<1008
    y=d.values[864:1008];b=aa[864]['b'][:144];zz=z[864][:144];f=metric_function(y,b,zz,np.ones(144))
    beta=np.ones(zz.shape[-1])*.01;p=np.maximum(b+zz@beta,1)
    np.testing.assert_allclose(f(beta)[0],[metrics(y,p)[k]/metrics(y,b)[k] for k in KEYS],rtol=1e-12)
    source=ROOT.parent/'round18_complement_20261103/runs'/NAME
    (OUT/'prepared').mkdir(parents=True,exist_ok=True);(OUT/'predictions').mkdir(exist_ok=True);(OUT/'submissions').mkdir(exist_ok=True)
    hashes={}
    for o in ALL:
        a=dict(b=aa[o]['b'],mape=pp[o]['mape'],masked1e4=pp[o]['masked1e4'])
        np.savez_compressed(OUT/'prepared'/f'{o}.npz',**a);hashes[str(o)]=sha(OUT/'prepared'/f'{o}.npz')
        p=predict(a);np.testing.assert_array_equal(p,np.load(source/f'prediction_{o}.npy'))
        np.save(OUT/'predictions'/f'prediction_{o}.npy',p)
        if o==1728:csv(d,p,OUT/'submissions'/CSV)
    write(OUT/'selection.json',dict(selected=selected,highest_mean_gain_candidate=peak,baseline=baseline,diagnosis=diagnosis,
        input_sha256=hashes,csv_sha256=sha(OUT/'submissions'/CSV),official_score=None,
        candidates_checked=119,prediction_arrays_checked=checked,qualifying_candidates=len(eligible),
        selection_rule='Qualify first; prefer five improving metrics, then leave-one-interval-out robustness, then mean relative gain.',
        limitations='All six overlapping intervals are reused development data; leave-one-out here omits scores, not model retraining.',
        checks=dict(prefix_pack_unchanged=True,exact_five_risk_loss=True),source=sha(__file__)))
    write(OUT/'all_results.json',dict(rows=rows))
    c=selected['comparison'];lines=['# Round18：条件专家的增益为何难以融合','',
      '本轮未访问或提交评分网站。以下均为已反复使用的六个重叠历史区间，不能当成独立测试结果。','',
      f'交付：`submissions/{CSV}`。固定以Round16完整融合为参考，四项均值改善、6/6区间综合相对误差下降，平均下降{c["gain_percent"]:.6f}%。','',
      '|指标|Round16历史均值|Round18历史均值|逐区间相对改善均值|','|---|---:|---:|---:|']
    for k in KEYS:lines.append(f'|{k}|{baseline["mean_metrics"][k]:.6f}|{selected["mean_metrics"][k]:.6f}|{c["metric_gains"][k]:+.6f}%|')
    lines+=['','改善先按区间求误差比再平均，不等于两个原始均值的直接比值。正值为改善。四项改善指六区间平均，不代表每个区间都改善四项。',
      '',f'最大单区间单指标退步{c["worst_regression"]:.6f}%。逐个删除任一区间后，其余五区间仍有四项平均改善且综合下降；这里只重算汇总，不是重新训练或独立交叉验证。',
      '', '## 诊断','',
      'MAE偏向条件中位数，RMSE偏向条件均值，MAPE偏向逆真实值加权中位数。Masked指标又只评价真实流量超过阈值的集合。因此五个专家估计的是不同决策，不能把各自最低分视作五份可直接互换的真实流量估计。',
      '', '仅将基准预测抬到1e4/1e5阈值，就分别解释了Masked专家约67.63%/82.10%的原始均值收益。这是诊断分解，不是因果归因。对于真实值高于阈值的位置，抬到阈值不会增加误差；可部署门控事先不知道哪些位置满足真实阈值。',
      '', '例如真实流量100，硬抬到100000会产生99900%的相对误差。单项巨额收益主要来自条件计分集合，直接平均会把这些高预测带进低流量位置。','',
      '## 本轮实验','',
      '- 32个中心化门控：原始、扣阈值、Toto分位数近似条件分布、前缀历史条件中心；结合均值、最差风险和允许一项小退步的目标。最好仍只有三项平均改善。',
      '- 42个形状门控：按专家排序重排基准分布、保持每网格全天总量的时间修正、保持每时刻全网总量的网格修正；含固定与因果拟合版本。',
      '- 45个互补组合：事先列出的六条代表路线，两两以25%/50%/75%固定比例组合。所有配置及失败结果保存在all_results.json和各实验目录。',
      '', '## 冻结交付方法','',
      '沿用Round16基准b、Round17 MAPE专家和Masked1e4专家，不新增大模型，也不再训练单项LSTM。专家差值先限制为基准的±25%；Masked1e4分支去掉每网格跨时间的总量偏移，MAPE分支去掉每时刻跨网格的总量偏移，再各取10%修正并等权平均。最终每点相对Round16改动不超过2.5%。',
      '', '修正投影：z = d - b·sum(d)/sum(b)。时间分支沿时间求和，网格分支沿网格求和；最后相对幅度缩放不改变对应零和性质。输出下限1可能产生极小总量偏差；这是预测正值约束，不是声称真实Cell和Grid满足物理守恒。',
      '', '创新点在于分离条件专家的水平偏置和可迁移形状，再用两种互补的受限修正；投影、加权组合及排序映射都是标准方法，不声称发明新算法。',
      '', f'本轮最高综合降幅候选是{peak["comparison"]["gain_percent"]:.6f}%，但其MAE收益很脆弱，去掉部分区间就不再满足四项改善；交付选用更稳健的{c["gain_percent"]:.6f}%版本。尚无五项同时改善的达标版本，也没有大幅提升或官网领先的证据。',
      '', '## 复现','',
      'CPU即可重放，沿用requirements.cpu.txt。解压Round18发布包到competition目录，保持portal_routes_20261031与round18_grid273_20261103相邻。包内含冻结输入，因此重放不需要GPU或下载基础大模型。',
      '```text','python portal_routes_20261031/round18_delivery.py replay','```','',
      '完整研究重跑还需Round17发布包中的prepared/champions/empirical输入，然后执行：','```text',
      'python portal_routes_20261031/round18_centered.py','python portal_routes_20261031/round18_shape.py',
      'python portal_routes_20261031/round18_complement.py','python portal_routes_20261031/round18_delivery.py build','```',
      '', 'selection.json记录来源、数据摘要、选择规则和完整分数；verification.json记录重放与CSV检查。没有用官方评分推导隐藏标签，未消耗提交次数。']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    replay()
    print('FROZEN',selected['name'],selected['mean_metrics'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['build','replay']);a=p.parse_args()
    globals()[a.command]()
