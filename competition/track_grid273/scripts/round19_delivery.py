"""Audit all Round19 results and replay the frozen stronger four-metric candidate."""
from round19_core import *
from round19_projected import delta,project
from round19_benefit import losses
import argparse,copy,platform,shutil

NAME='mix_four_risks_project_parent_c0.1_mape_w0.25'
CSV='grid273_FULL_FUSION_ROUND19.csv'

def parents(d):
    m=pd.read_csv(ROOT/'data/grid273/grid_cell_membership.csv').set_index('grid_id')
    return np.array([int(m.loc[g,'cell_id'].split('_')[1])-1 for g in d.columns])

def predict(a,anchor,parent):
    projected=np.maximum(a['b16']+delta(a['b16'],a['mape'],'parent',.1,parent),1)
    return .75*anchor+.25*projected

def replay():
    d=Data();parent=parents(d);aa={o:load(o) for o in ALL};ps={};m=read(OUT/'selection.json')
    for o,a in aa.items():
        anchor=np.load(OUT/'delivery'/f'anchor_{o}.npy');ps[o]=predict(a,anchor,parent)
        np.testing.assert_array_equal(ps[o],np.load(OUT/'delivery'/f'prediction_{o}.npy'))
        assert sha(OUT/'prepared'/f'{o}.npz')==m['input_sha256'][str(o)]
        assert np.isfinite(ps[o]).all() and ps[o].min()>=1
        assert np.max(abs(ps[o]-a['b16'])/a['b16'])<=.100001
    fresh=assess(ps,aa)
    assert fresh['qualifies']
    for ref in ['vs_round18','vs_round16']:
        np.testing.assert_allclose(list(fresh[ref]['metric_gains'].values()),list(m['selected'][ref]['metric_gains'].values()),atol=1e-10)
    dest=OUT/'submissions'/CSV;csv(d,ps[1728],dest);assert sha(dest)==m['csv_sha256']
    table=pd.read_csv(dest);assert table.shape==(289,274) and table.columns.tolist()==['timestamp',*d.columns]
    assert pd.DatetimeIndex(pd.to_datetime(table.timestamp)).equals(d.timestamps[1728:])
    np.testing.assert_allclose(table[d.columns].to_numpy(),ps[1728],rtol=1e-12,atol=1e-8)
    write(OUT/'verification.json',dict(exact_replay_all_seven=True,csv_verified=True,csv_sha256=sha(dest),data=d.fingerprint,
        python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,source=sha(__file__)))
    print('ROUND19_REPLAY_OK',fresh['vs_round18'],fresh['vs_round16'],flush=True)

def build():
    d=Data();aa={o:load(o) for o in ALL};parent=parents(d);rows=[];checked=0
    refs={key:[metrics(d.values[o:o+289],aa[o][key]) for o in ORIGINS] for key in ['b','b16']}
    for path in sorted((OUT/'runs').glob('*/result.json')):
        old=read(path);ps={o:np.load(path.parent/f'prediction_{o}.npy') for o in ALL}
        for p in ps.values():assert p.shape==(289,273) and np.isfinite(p).all() and p.min()>=0;checked+=1
        fresh=assess(ps,aa)
        for k in KEYS:np.testing.assert_allclose(fresh['mean_metrics'][k],old['mean_metrics'][k],rtol=1e-12)
        row=dict(name=old['name'],**fresh)
        row['leave_one_interval_out']={key:[compare([s for j,s in enumerate(fresh['scores']) if j!=i],[s for j,s in enumerate(ref) if j!=i]) for i in range(6)] for key,ref in refs.items()}
        rows.append(row)
    assert len(rows)==114,len(rows)
    eligible=[r for r in rows if r['qualifies']]
    selected=max(eligible,key=lambda r:(r['vs_round18']['metric_wins']==5,r['vs_round18']['gain_percent']))
    assert selected['name']==NAME
    # New feature/label chain is prefix-isolated; existing expert prefix checks remain applicable.
    altered=copy.deepcopy(d);altered.values[1008:]=1e12
    xx={o:features(d,o,a) for o,a in aa.items()};zz={o:basis(a) for o,a in aa.items()}
    np.testing.assert_array_equal(features(d,1008,aa[1008]),features(altered,1008,aa[1008]))
    left=mature(d,aa,zz,xx,1008);right=mature(altered,aa,zz,xx,1008)
    for k in left:np.testing.assert_array_equal(left[k],right[k])
    assert left['t'].max()<1008
    projected_checks=[]
    for o,a in aa.items():
        b=a['b16'];r=np.log1p(a['mape'])-np.log1p(b)
        for axis in [0,1]:
            z=project(b,r,.1,axis)
            assert (abs(z)<=b*.10000001).all()
            assert np.max(abs(z.sum(axis))/b.sum(axis))<1e-10
        for mode in ['parent','block72','block144']:
            z=delta(b,a['mape'],mode,.1,parent);assert (abs(z)<=b*.10000001).all()
        projected_checks.append(o)
    # Exact first-order normalized RMSE target and exact normalized absolute-risk differences.
    y=d.values[864:1008];b=aa[864]['b'][:144];p=np.maximum(b*.95,1);w=np.ones_like(y)
    old=metrics(y,b);new=metrics(y,p)
    expected=((new['MAE']/old['MAE']-1)+.5*((new['RMSE']/old['RMSE'])**2-1)+sum(new[k]/old[k]-1 for k in KEYS[2:]))/5
    np.testing.assert_allclose(losses(y,b,p,w).mean(),expected,rtol=1e-10,atol=1e-12)
    (OUT/'delivery').mkdir(exist_ok=True);(OUT/'submissions').mkdir(exist_ok=True)
    hashes={};max_change=0
    for o,a in aa.items():
        anchor=np.load(ROOT.parent/f'round18_centered_20261103/runs/distribution_c0.1_allow_mape/prediction_{o}.npy')
        p=predict(a,anchor,parent);np.testing.assert_array_equal(p,np.load(OUT/'runs'/NAME/f'prediction_{o}.npy'))
        np.save(OUT/'delivery'/f'anchor_{o}.npy',anchor);np.save(OUT/'delivery'/f'prediction_{o}.npy',p)
        hashes[str(o)]=sha(OUT/'prepared'/f'{o}.npz');max_change=max(max_change,float(np.max(abs(p-a['b'])/a['b'])))
        if o==1728:csv(d,p,OUT/'submissions'/CSV)
    baseline={key:{k:float(np.mean([s[k] for s in ref])) for k in KEYS} for key,ref in refs.items()}
    write(OUT/'selection.json',dict(selected=selected,baselines=baseline,input_sha256=hashes,csv_sha256=sha(OUT/'submissions'/CSV),
        candidates=114,qualified=len(eligible),prediction_arrays_checked=checked,max_relative_change_vs_round18=max_change,
        official_score=None,exposed_history=True,source=sha(__file__),checks=dict(prefix_features=True,prefix_training_labels=True,
        projected_bounds_and_sum=True,loss_equivalence=True),selection_rule='Qualify against both Round18 and Round16; prioritize five metrics, then larger gain vs Round18.'))
    write(OUT/'all_results.json',dict(rows=rows))
    (OUT/'requirements.cpu.txt').write_text('numpy==2.4.1\npandas==2.3.3\nscipy==1.18.1\nlightgbm==4.7.0\n',encoding='utf-8')
    c=selected['vs_round18'];lines=['# Round19：扩大四指标共同改善幅度','',
      f'推荐文件：`submissions/{CSV}`。未提交比赛网站，官方效果未知。六个重叠历史区间已反复用于开发。',
      '',f'相对Round18综合相对误差再下降**{c["gain_percent"]:.6f}%**，四项平均改善，6/6区间综合下降；相对Round16累计下降**{selected["vs_round16"]["gain_percent"]:.6f}%**，同样四项、6/6区间改善。',
      '', '|指标|Round18历史均值|Round19历史均值|相对Round18改善|相对Round16改善|','|---|---:|---:|---:|---:|']
    for k in KEYS:lines.append(f'|{k}|{baseline["b"][k]:.6f}|{selected["mean_metrics"][k]:.6f}|{c["metric_gains"][k]:+.6f}%|{selected["vs_round16"]["metric_gains"][k]:+.6f}%|')
    lines+=['','正值为改善。先逐区间求误差比再平均，不能用两列原始均值直接还原；四项指区间平均，不代表每个区间均改善四项。',
      '',f'相对Round18最差单区间单指标退步{c["worst_regression"]:.6f}%，相对Round16为{selected["vs_round16"]["worst_regression"]:.6f}%，均小于2%。',
      '', '## 需要保留的取舍','',
      'Masked@1e5相对Round18退步0.346480%。MAE收益较薄：逐个删除一个区间后，相对Round18只有3/6种汇总仍保持四项改善；相对Round16为5/6。故本轮候选满足用户的平均四项、多数区间要求，但不满足Round18额外采用的全部删区间稳定性条件。本轮明确以扩大合格增益排序，不把它称为更稳健或官方更优。',
      '', '## 114个候选的路线与失败原因','',
      '- 层级/时段可靠性：16个训练配置，含全局—父小区—网格共享，均值/最差风险、弱化MAPE目标和两种正则；直接与内验证回退共32个候选。综合最大可改善约1.20%，但主要只有MAPE改善，未达标。',
      '- 修正收益树：8个训练配置，分别回归标准化损失变化、Huber回归、改善事件分类及代价加权分类；硬/软决策共16个候选。稀有低流量的巨大相对损失使收益预测难以迁移，单独均未达标。',
      '- 逐点限幅投影：时间、72/144点时间块、全网、父小区，两个幅度、两个专家及等权，共30候选。修复旧方法一个离群位置压缩整组修正的问题，但单独仍最多三项改善。',
      '- 互补组合：上述四条代表路线和三个已冻结的四指标保护门控，统一10%/25%/50%混合，共36个候选。只有两个同时通过相对Round18和Round16的验收，选增益较大者。',
      '', '## 冻结方法与直觉','',
      '以Round17 MAPE专家相对Round16的对数差作为方向，在每个时刻、每个父小区内求z=b·clip(r−λ,−0.1,0.1)，使sum(z)=0。用二分法求λ。因此每个位置分别限幅，而不因单个离群点缩小整组修正。父小区分组来自公开membership，仅作为正则化分组，不假定Cell与Grid真实值满足物理守恒。',
      '', '新投影预测占25%，此前Round18的distribution_c0.1_allow_mape门控占75%；所有区间、所有网格使用相同最终比例。后者保护MAE/RMSE/Masked四项，前者提供相对误差改善，凸组合还有部分相反偏差抵消。输出下限1会造成很小的投影总量偏差，检验对下限前的投影进行。',
      '', '这是标准有界投影、层级收缩、损失感知学习及组合的应用研究，不声称发明新算法。没有新增预训练大模型，没有使用隐藏标签、官网反馈拟合或未来真值决定门控。未达标路线的模型和记录保留。',
      '', '## 验证与复现','',
      '114个候选、798份预测已重算五项评分。新特征和训练样本通过未来数据修改不变检查，投影通过限幅和总量检查，GPU门控及树模型保存/加载一致。原Round17/18专家的前缀检查直接复用。',
      '', '独立重放交付：解压发布包后安装round19_active_20261103/requirements.cpu.txt，再执行：','```text',
      'python portal_routes_20261031/round19_delivery.py replay','```','',
      '重跑层级训练需CUDA PyTorch环境（本轮RTX5090、PyTorch2.11.0+cu130）；固定随机种子42。包内prepared包含冻结专家输入，直接运行以下命令，不运行prepare：','```text',
      'python portal_routes_20261031/round19_hierarchical.py',
      'python portal_routes_20261031/round19_hierarchical.py --four',
      'python portal_routes_20261031/round19_benefit.py',
      'python portal_routes_20261031/round19_benefit.py --classify',
      'python portal_routes_20261031/round19_projected.py',
      'python portal_routes_20261031/round19_complement.py',
      'python portal_routes_20261031/round19_delivery.py build','```',
      '', '重跑最后的互补组合还需包内三个冻结Round18锚点目录。发布包保留全部模型和记录，省略可重算的失败候选预测及树逐点cost缓存；完整重建后才能运行build。单独replay不需要GPU、不重新训练。']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');replay()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['build','replay']);args=parser.parse_args();globals()[args.command]()
