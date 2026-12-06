"""Evaluate complete candidates; only a simultaneous >=5% result is deliverable."""
from round30_cpu import *

def main():
    d=Data();aa=load();rows=[];neural=[]
    for folder in sorted((OUT/'neural').iterdir()):
        for step in [100,200,400,800]:
            seeds={s:{o:np.load(folder/f's{s}/{o}/prediction{step}.npy') for o in ALL} for s in [42,1903]}
            for seed,ps in seeds.items():
                row=dict(family='neural',name=f'{folder.name}_s{seed}_step{step}',report=assess(d,aa,ps));rows.append(row);neural.append(row)
            ensemble={o:np.mean([seeds[s][o] for s in seeds],axis=0) for o in ALL}
            for amount in [0.1,.25,.5,.75,1.]:
                ps={o:aa[o]['b']+amount*(ensemble[o]-aa[o]['b']) for o in ALL}
                name=f'{folder.name}_2seeds_step{step}_mix{amount}';dest=OUT/'neural_ensembles'/name;dest.mkdir(parents=True,exist_ok=True)
                for o,p in ps.items():np.save(dest/f'prediction_{o}.npy',p)
                row=dict(family='neural_ensemble',name=name,folder=dest.relative_to(OUT).as_posix(),report=assess(d,aa,ps));rows.append(row);neural.append(row)
    write(OUT/'neural_screen.json',dict(rows=neural,complete=True))
    for branch in ['convex','trees']:
        screen=read(OUT/branch/'screen.json');assert screen['complete']
        for row in screen['rows']:
            for mode in ['direct','guarded']:
                suffix='' if branch=='convex' else f'/s{row["step"]}_a{row["amount"]}'
                rows.append(dict(family=branch,name=row['name']+suffix+'/'+mode,folder=branch+'/'+row['name']+suffix+'/'+mode,report=row[mode]))
    screen=read(OUT/'decisions/screen.json');assert screen['complete']
    for row in screen['rows']:rows.append(dict(family='decisions',name=row['name'],folder='decisions/'+row['name'],report=row['report']))
    screen=read(OUT/'direct/screen.json');assert screen['complete']
    for row in screen['rows']:rows.append(dict(family='direct_raw',name=row['name']+f'_s{row["step"]}_a{row["amount"]}',folder=row['folder'],report=row['report']))
    target=[r for r in rows if r['report']['reaches_target']]
    # Primarily rank by the weaker of MAE/RMSE: neither can hide behind the other.
    ranked=sorted(rows,key=lambda r:min(r['report']['gains'].values()),reverse=True)
    write(OUT/'comparison.json',dict(target='MAE >=5% and RMSE >=5% vs Round11, both fold-relative and raw means',
        complete=True,rows=rows,target_candidates=target,descriptive_top=ranked[:10],official_scores_used=False,automatic_submission=False))
    exports=[]
    for row in target:
        if 'folder' not in row:continue
        p=np.load(OUT/row['folder']/'prediction_1728.npy');dest=OUT/'qualified';dest.mkdir(exist_ok=True)
        path=dest/(row['family']+'_'+row['name'].replace('/','_')+'.csv');csv(d,p,path);exports.append(path.relative_to(OUT).as_posix())
    write(OUT/'decision.json',dict(reaches_target=bool(target),qualified_csvs=exports,automatic_submission=False,
        previous_csv_unchanged=True,target_individual_gain_percent=5))
    text=['# Cell30 Round30：双指标各下降5%的专项研究','',
        '**未达到目标；未生成新的达标CSV、未提交比赛。**' if not target else '**历史目标候选已保存；未提交比赛，仍需独立验证。**','',
        '基准固定Round11。MAE与RMSE分别至少下降5%，同时核对原始指标均值和逐折相对误差均值，至少四个历史区间双指标平均改善。其他三项不参与训练/筛选。所有历史已反复暴露，不能用历史选型代替官方验证。','',
        '## 实际执行','',
        '- RTX5090从随机权重重训56次LSTM（4配置×2种子×7起点），100/200/400/800步保存224份检查点。比较asinh原始幅度变换、log变换、64/128隐藏宽度和MAE权重0.5/0.75。仅原训练数据，无教师模型。',
        '- 6组双指标凸组合，允许预测水平缩放及流量分段权重；只用成熟历史训练。',
        '- 24组树残差配置：MAE、MSE与平滑MAE/MSE混合目标，7/31叶，64/256轮，修正比例0.5/1。时间验证通过才允许guarded部署。',
        '- 27组既有分位数专家的双风险决策、12组曲线平滑；分位数尾部未知，使用常数尾部近似，不能宣称真实分布已校准。',
        '- 追加直接原始数据树模型：每2小时取一个训练起点、每小时取一个预测标签，42次模型拟合，比较64/256轮与0.25/0.5/1组合比例，共36个候选。历史同钟点邻域、短期水平、时刻与小区特征均限定在起点之前。',
        '- 单种子、新LSTM双种子平均及与Round11的0.1/0.25/0.5/0.75/1比例结合都留档。只把弱项也达5%的同一候选作为目标结果。','',
        '## 内部结果（不作为达标交付）','',
        '|分支|MAE改善|RMSE改善|双指标改善区间|','|---|---:|---:|---:|']
    for r in ranked[:10]:
        a=r['report'];text.append('|%s|%+.6f%%|%+.6f%%|%d/6|'%(r['name'],a['gains']['MAE'],a['gains']['RMSE'],a['fold_wins']))
    text+=['','## 空间诊断','',
        'capacity_diagnostic.json是使用全部历史验证真值拟合的乐观诊断，绝不能当作部署模型，也不导出预测。它只考察已冻结专家的组合空间，不能证明所有算法都不可能达到5%。小区独立分支达到迭代上限，明确记录失败，不把它称为已求得最优上界。','',
        '专项训练没有自动增加可预测信息。强行增加模型权重或训练轮数可能降低训练损失，但未带来两个未来误差同时达到目标。时间检查拒绝的分支照实保留。','',
        '## 复现与文件','',
        'round30_neural.py在原GPU环境执行；round30_cpu.py convex/trees和round30_decisions.py在本机执行。模型参数、权重、学习曲线、全部回测与正式预测均保留。来源是先前冻结的Cell30预测及原1728行公开训练数据，新增训练不使用官方隐藏标签。',
        'GPU验证结果见gpu_verification.json；CPU验证见verification.json。推荐文件仍是前轮交付，没有将未达标结果覆盖为新最佳。','']
    (OUT/'README.md').write_text('\n'.join(text),encoding='utf-8')
    print('REPORT30',len(rows),'target',len(target),'top',ranked[0]['name'],ranked[0]['report']['gains'],flush=True)

if __name__=='__main__':main()
