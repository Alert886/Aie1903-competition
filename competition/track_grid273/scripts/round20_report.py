"""Publish measured official feedback and reject unstable calibration candidates."""
from round20_robust import *
from round20_online import select
import copy,platform

def main():
    d=Data();aa={o:load(o) for o in ALL};screen=read(OUT/'screen.json');assert screen['complete'] and len(screen['rows'])==8
    rows=[];checked=0
    for f in sorted((OUT/'runs').glob('*/result.json')):
        r=read(f);ps={o:np.load(f.parent/f'prediction_{o}.npy') for o in ALL}
        if r['name']!='online_selector':
            records={z['origin']:z for z in r['records']}
            for o,a in aa.items():
                rec=records[o]
                if 'beta' not in rec:replay=a['b'].copy()
                else:
                    z=basis(d,o,a,r['mode'],r['cap']);z[~support(o)]=0
                    replay=np.maximum(a['b']+z@np.array(rec['beta']),1)
                np.testing.assert_array_equal(replay,ps[o])
        for o,p in ps.items():
            assert p.shape==(289,273) and np.isfinite(p).all() and p.min()>=0
            if r['name']!='online_selector':
                assert np.max(abs(p-aa[o]['b'])/aa[o]['b'])<=r['cap']+1e-6
                # Output floor can add at most one unit per prediction entry.
                assert abs((p-aa[o]['b']).sum())<=.002001*aa[o]['b'].sum()+p.size
            checked+=1
        fresh=assess(ps,aa)
        for k in KEYS:np.testing.assert_allclose(fresh['mean_metrics'][k],r['mean_metrics'][k],rtol=1e-12)
        rows.append(dict(name=r['name'],**fresh))
    assert len(rows)==9
    # The new layer does not access labels or context after its forecast origin.
    other=copy.deepcopy(d);other.values[1008:]=1e12
    np.testing.assert_array_equal(context(d,1008),context(other,1008))
    zz={o:basis(d,o,a,'frequency',.05) for o,a in aa.items()}
    first=mature(d,aa,zz,1008);second=mature(other,aa,zz,1008)
    for k in first:np.testing.assert_array_equal(first[k],second[k])
    assert first['t'].max()<1008
    y=first['y'];b=first['b'];z=first['z'];beta=np.ones(z.shape[-1])*.01
    f=risk_function(y,b,z,np.ones_like(y));p=np.maximum(b+z@beta,1)
    np.testing.assert_allclose(f(beta)[0],[metrics(y,p)[k]/metrics(y,b)[k] for k in KEYS],rtol=1e-12)
    pool={r['name']:{o:np.load(OUT/'runs'/r['name']/f'prediction_{o}.npy') for o in ALL} for r in screen['rows']}
    pool['prior_round18']={o:np.load(ROOT.parent/f'round18_grid273_20261103/predictions/prediction_{o}.npy') for o in ALL}
    chosen,record=select(d,1008,aa,pool)
    altered_pool={name:{o:(np.zeros_like(v)+1e10 if o>=1008 else v) for o,v in ps.items()} for name,ps in pool.items()}
    chosen2,record2=select(other,1008,aa,altered_pool)
    assert chosen==chosen2 and record==record2
    accepted=[r for r in rows if r['qualifies']];best=max(accepted,key=lambda r:r['comparison']['gain_percent']) if accepted else None
    file=None
    if best:
        (OUT/'submissions').mkdir(exist_ok=True);file=OUT/'submissions/grid273_FULL_FUSION_ROUND20.csv'
        csv(d,np.load(OUT/'runs'/best['name']/'prediction_1728.npy'),file)
    feedback=read(OUT/'official_feedback.json');audit=read(OUT/'overfit_diagnostics.json')
    write(OUT/'comparison.json',dict(rows=rows,selected=best,official_feedback=feedback,exposed_history=True,
        predictions_checked=checked,source=sha(__file__),automatic_submission=False,csv=file.name if file else None))
    write(OUT/'verification.json',dict(prefix_context=True,prefix_training_pack=True,prefix_policy_selection=True,loss_metrics_equal=True,
        saved_predictions_checked=checked,coefficient_replay_exact=True,data=d.fingerprint,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,source=sha(__file__)))
    (OUT/'requirements.cpu.txt').write_text('numpy==2.4.1\npandas==2.3.3\nscipy==1.18.1\n',encoding='utf-8')
    lines=['# Round20：Round19官方反馈与过拟合审查','',
      '**Round19官方只改善三项，未通过至少四项改善要求；不再标为已验证的综合升级。**本轮未提交。Round18未取得官方成绩，不能用回测均值冒充Round18官网对照。','',
      '|指标|Round16官方|Round19官方|相对改善|','|---|---:|---:|---:|']
    for k in KEYS:lines.append(f'|{k}|{feedback["round16"]["metrics"][k]:.4f}|{feedback["round19"]["metrics"][k]:.4f}|{feedback["metric_gains"][k]:+.6f}%|')
    lines+=['',f'来源：[已登录门户提交记录]({feedback["source"]})，Round19时间{feedback["round19"]["time"]}，编号{feedback["round19"]["id"]}。综合相对误差平均改善{feedback["gain_percent"]:.6f}%，回测为0.318304%；这个内部平均不是官方综合分。',
      '', '## 审查结论','',
      '有明确的选择不稳定性及泛化不足信号，不能仅凭一次官方结果断言全部由过拟合导致。没有发现新增层读取未来标签、错误列顺序或负值的问题；基准与单项模型的既有前缀检查继续有效。但训练样本无泄漏，并不代表反复用同一验证集筛超参数没有过拟合。',
      '',f'- 六折名义{audit["evaluated_time_rows"]}个时间行实际只覆盖{audit["unique_time_rows"]}个唯一时间点（{audit["unique_days"]:.1f}天），区间重叠且已多轮反复查看。',
      '- Round19为了更大平均收益放弃全删区间稳定性优先。相对Round18，只有3/6种删除区间后的汇总保留四项改善。MAE的历史改善0.0143%（相对Round16）很薄。',
      '- 时间块与父小区联合重采样500次，493次有效：MAE改善占47.67%，四项改善且综合下降占43.20%。这是对已经选中的候选做敏感性审查，不是选择后有效置信区间或真实成功概率。',
      '- Round19正式预测总量相对Round16增加0.8312%，回测最大正增加约0.3168%；正式绝对修正约0.9787%，回测最多0.6580%。正式起点的校准幅度已超出回测中见过的范围，但无法由聚合分数定位具体网格因果。',
      '- 回测主要覆盖工作日，正式目标主要周六。公开训练历史太短，没有同协议的独立周六验证；不能靠增加参数或更多GPU消除这一证据缺口。',
      '', '## 论文与开源调研如何改变实验','',
      '- [PETSA（PUT@ICML2025）](https://github.com/BorealisAI/PETSA)及[TAFAS（AAAI2025）](https://github.com/kimanki/TAFAS)：借鉴小参数、结构保持校准。已检查PETSA源码，原实现需逐步到达的部分/完整标签；本任务只允许公开前缀，故不照搬未来测试段更新。',
      '- [Multi-layer Stack Ensembles（AutoML2025）](https://proceedings.mlr.press/v293/bosch25a.html)：借鉴时序集成与模型选择，检验组合而非假定复杂堆叠一定有利。',
      '- [稳健训练后选型（KBS2026，作者说明）](https://marcsemperlloret.com/publications/robust-post-training-model-selection/)和[官方示例仓库](https://github.com/MarcSemperLloret/Decision-Support-Protocol-for-Spatiotemporal-Forecasting)：对选择不稳定性进行显式诊断，不把作者的节点位移扰动生搬到本赛道。',
      '', '## 新实验结果','',
      '事先固定四条路线×两幅度，不在结果出来后扩大搜索；另做一条按过去已兑现标签决定路线的时间顺序选型。新校准总体偏移限制0.2%，逐点限制2.5%或5%；分块集成对八次重采样拟合取平均并按系数分散程度收缩。频率路线采用日内正余弦及曲率惩罚，是小型结构约束对照，不是PETSA完整复现。',
      '', '|路线|平均相对改善|改善指标数|改善区间|删区间稳定|晋级|','|---|---:|---:|---:|---|---|']
    for r in rows:
        c=r['comparison'];lines.append(f'|{r["name"]}|{c["gain_percent"]:+.6f}%|{c["metric_wins"]}/5|{c["fold_wins"]}/6|{r["stable"]}|{r["qualifies"]}|')
    lines+=['',('选中：'+best['name'] if best else '**没有产生满足稳健晋级条件的新候选，不导出新的推荐CSV。保留Round16作为官方对照；Round18仍只是历史候选。**'),
      '', '这里恢复删区间稳定性要求。时间顺序选型只按过去决定当前策略，但基础专家、方法设计及历史区间均已被研究过；不能声称获得新的独立测试集。未来要验证明显且可迁移的提升，最有价值的是更多同口径历史、尤其未用于选择的周末区间，而不是继续放大同一六折上的小幅最优。',
      '', '## 复现','',
      '冻结输入和所有结果见发布包；CPU即可运行，不需要下载基础模型或安装外部仓库代码。安装本目录requirements.cpu.txt。不要执行prepare，除非另有Round19原目录。','```text',
      'python portal_routes_20261031/round20_audit.py',
      'python portal_routes_20261031/round20_robust.py run',
      'python portal_routes_20261031/round20_online.py',
      'python portal_routes_20261031/round20_report.py','```',
      '', '只复核已有结果可跳过训练命令，直接运行report。官方分数独立保存在official_feedback.json，训练程序不读取此文件。随机种子42，包中保留配置、系数、求解状态、评分及来源链接。']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('REPORT20',len(rows),'selected',best['name'] if best else None,'checked',checked,flush=True)

if __name__=='__main__':main()
