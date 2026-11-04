"""Report all specialists, dynamic gates, classification quality and limitations."""
from round27_gate import *
from collections import Counter

def main():
    d=Data();aa={o:load(o) for o in ALL};screen=read(OUT/'gate_screen.json');assert screen['complete']
    anchored=OUT/'anchored_gates/gate_screen.json'
    if anchored.exists():
        extra=read(anchored);assert extra['complete']
        screen['rows'] += [dict(r,result_path=f'anchored_gates/gates/{r["name"]}') for r in extra['rows']]
    spec=read(OUT/'specialists.json');recovery=read(OUT/'recovery/formal_replay.json');candidates=[];controls={}
    for budget in [.1,.3]:
        ps={o:a['b']+budget*np.clip(a['p'][...,1:]-a['b'][...,None],-.5*a['b'][...,None],.5*a['b'][...,None]).mean(-1) for o,a in aa.items()}
        name=f'uniform_b{budget}';dest=OUT/'controls'/name;dest.mkdir(parents=True,exist_ok=True)
        for o,p in ps.items():np.save(dest/f'prediction_{o}.npy',p)
        r=assess(d,aa,ps);controls[name]=r
        if r['qualifies']:candidates.append(dict(name=name,kind='fixed_control',result=r,path=f'controls/{name}'))
    for row in screen['rows']:
        if row['promoted']:candidates.append(dict(name=row['name'],kind='guarded_gate',result=row['guarded'],path=row.get('result_path',f'gates/{row["name"]}')+'/guarded'))
    # Prefer candidates preserving both masked metrics and the three middle-band diagnostics.
    protected=[r for r in candidates if r['result']['protects']]
    chosen=max(protected or candidates,key=lambda r:r['result']['comparison']['gain_percent']) if candidates else None
    representative=chosen or dict(name=max(screen['rows'],key=lambda r:r['guarded']['comparison']['gain_percent'])['name'],kind='guarded_gate')
    if not chosen:
        row=next(r for r in screen['rows'] if r['name']==representative['name']);representative.update(result=row['guarded'],path=row.get('result_path',f'gates/{row["name"]}')+'/guarded')
    csvfile=None
    if chosen:
        p=np.load(OUT/chosen['path']/'prediction_1728.npy');file=OUT/'submissions/cell30_FULL_FUSION_ROUND27.csv';csv(d,p,file);csvfile=file.name
    classification={}
    for mode in ['soft','cdf','classifier']+(['anchored'] if anchored.exists() else []):
        counts=np.zeros((3,3),int);brier=[];true_mid_pred_high=0;middle=0
        for o in [864,1008,1152,1439]:
            location=OUT/'anchored_gates' if mode=='anchored' else OUT
            models=read(location/f'gates/{mode}_b0.1_global/models_{o}.json');a=aa[o];prob=np.zeros((*a['b'].shape,3))
            for m in models:
                cells=np.arange(30)%5==m['group'];prob[:,cells]=probability(a['b'][:,cells],a['x'][:,cells],m['calibration'])
            y=np.digitize(d.values[o:o+289],[3e5,1e6]);guess=prob.argmax(-1)
            np.add.at(counts,(y.ravel(),guess.ravel()),1)
            brier.append(float(((prob-np.eye(3)[y])**2).sum(-1).mean()))
            middle+=int((y==1).sum());true_mid_pred_high+=int(((y==1)&(guess==2)).sum())
        classification[mode]=dict(confusion=counts.tolist(),brier_mean=float(np.mean(brier)),
            middle_recall_percent=float(100*counts[1,1]/counts[1].sum()),middle_routed_high_percent=100*true_mid_pred_high/middle,
            scope='four later origins, target cells excluded from classifier training; overlapping prediction events')
    sources={task:dict(Counter(r['chosen'] for r in spec['selections'] if r['task']==task and r['origin']<1728)) for task in TASKS}
    early=assess(d,aa,{o:a['early'] for o,a in aa.items()});vs_early=assess(d,aa,{o:np.load(OUT/representative['path']/f'prediction_{o}.npy') for o in ALL},'early')
    write(OUT/'comparison.json',dict(selected=chosen,candidate=csvfile,controls=controls,gates=screen['rows'],early_rebuilt=early,
        representative=representative,representative_vs_early=vs_early,exposed_history=True,automatic_submission=False))
    write(OUT/'diagnostics.json',dict(classification=classification,specialist_source_counts=sources,early_csv_replay=recovery,
        caveat='Original early weights were lost; same-seed legacy reruns differ. Never assign old official scores to early_rebuilt.'))
    training=[read(p) for p in (OUT/'lstm').glob('*/*/*/complete.json')]
    lines=['# Round27 Cell30：恢复早期链路、五项专项与动态门控','',
        '**本轮未向门户提交。** 原始配方已恢复、缺失模型已重训；旧权重无法精确复原，新版本明确命名`early_rebuilt`。五项专项LSTM、专项选源和动态门控均已实际运行。','',
        '## 早期方案恢复边界','',
        f'从历史聊天恢复原导出源码，冻结原融合系数，重训三类形状LSTM及中段损失LSTM三种子，共42次缺失成员训练。与保存的旧final_fusion CSV平均相对差{100*recovery["mean_relative"]:.6f}%，最大相对差{100*recovery["max_relative"]:.6f}%；未通过严格复现容差。',
        '同配置同种子重复实验仍产生差异（见recovery/repeatability_probe.json）；旧训练的CUDA插值反向计算非确定，旧训练权重已经丢失。因此恢复的是可运行的完整配方和重训链路，**不是原权重或原官方成绩的精确复现**。保留旧CSV，不把它的分数贴给新模型；重训差异不能全部归因于某一种算子。',
        '恢复脚本默认严格检查；明确接受重训版本时运行 `round27_recover.py reconstruct --allow-retrained`。原始配方、引用源码、缺失成员权重和基础预测缓存随归档保存。基础大模型原始权重沿用既有固定版本下载说明。','',
        '## 五项分别训练','',
        '五个单项分别从随机权重训练共享LSTM，两个种子42/1903，保留300/600步，共70次训练、140个检查点。纯LSTM不读取其他模型预测。每项比较12路来源，包括旧融合、基础专家、两个LSTM训练长度、两个同钟点经验决策。Masked专项可明显损伤其他指标，不能单独当作综合提交。',
        '下表的“描述性最好”按已使用六折排序；“因果选源”只根据每个起点之前已成熟的同项目标误差选源，早期资料不足时使用预先指定600步LSTM。后续门控只接收因果选源输出，防止把全六折事后冠军反灌为历史样本。',
        '', '|目标|描述性最好来源|该来源目标均值|因果选源目标均值|因果选源相对Round11改善|','|---|---|---:|---:|---:|']
    for k,r in enumerate(spec['tasks']):
        best=r['descriptive_source_ranking'][0];s=r['causal_selector'];name=best['name']+('（阈值下限）' if k>=3 else '')
        lines.append(f'|{KEYS[k]}|{name}|{best["target_mean"]:.6f}|{s["mean_metrics"][KEYS[k]]:.6f}|{s["comparison"]["metric_gains"][KEYS[k]]:+.6f}%|')
    lines+=['', '这是本轮搜索范围内的比较，不是理论全局最低，也不是官方排名承诺。Masked候选统一应用相应阈值下限，故“round11（阈值下限）”不等于原Round11。各专项CSV位于submissions，名称明确SPECIALIST，均未提交。','',
        '## 动态整合','',
        '主实验固定16配置：固定权重/预测软分段/历史残差CDF/学习真实流量类别概率 × 0.1或0.3修正权重 × 总体或中段保护。另因分类器中段召回下降，登记4组anchored边界小幅修正：以原预测阈值为锚，最多偏移±0.25对数流量，正则仍0.05。门控根据所属流量段概率分配五项专项的混合比例；不是用未来真实流量路由。专家差值先限幅±50%，最终单点最多调整5%或15%。',
        '门控训练只用成熟历史标签；重复时间戳逆频率加权；五组小区轮流留出，新增层不使用目标组标签。内部最后三分之一成熟时间检验是否允许部署，最终仅guarded结果可以晋级。direct是省略部署验证的消融，不作为推荐。分类器使用小型强正则线性多分类，保留每次参数和类别概率。',
        '', '|配置|direct综合改善|guarded综合改善|guarded改善指标|改善区间|合格|','|---|---:|---:|---:|---:|---|']
    for r in screen['rows']:
        c=r['guarded']['comparison'];lines.append(f'|{r["name"]}|{r["direct"]["comparison"]["gain_percent"]:+.6f}%|{c["gain_percent"]:+.6f}%|{c["metric_wins"]}/5|{c["fold_wins"]}/6|{r["promoted"]}|')
    lines+=['','|同池等权对照|综合改善|改善指标|改善区间|','|---|---:|---:|---:|']
    for name,r in controls.items():
        c=r['comparison'];lines.append(f'|{name}|{c["gain_percent"]:+.6f}%|{c["metric_wins"]}/5|{c["fold_wins"]}/6|')
    frozen=OUT/'frozen_champions/gate_screen.json'
    if frozen.exists():
        lines+=['','### 五个历史单项冠军直接整合（额外4组诊断）','',
            '这四组在发现单项来源差异后额外登记，使用六折描述性最低的五个来源，因此含选型偏差，只作诊断，不允许据同六折成绩晋级。DESCRIPTIVE_BEST系列CSV是各单项目标的历史最优候选，不是综合推荐。',
            '', '|配置|direct平均改善|direct改善指标/区间|guarded平均改善|guarded改善指标/区间|','|---|---:|---|---:|---|']
        for r in read(frozen)['rows']:
            a=r['direct']['comparison'];b=r['guarded']['comparison'];lines.append(f'|{r["name"]}|{a["gain_percent"]:+.6f}%|{a["metric_wins"]}/5，{a["fold_wins"]}/6|{b["gain_percent"]:+.6f}%|{b["metric_wins"]}/5，{b["fold_wins"]}/6|')
    lines+=['',('历史验收选中：'+chosen['name']+'；尚未官方测试。' if chosen else '**没有方案达到至少四项改善、多数区间变好及稳定性验收；不替换Round11，不导出新推荐综合CSV。**'),
        '',f'报告代表分支：`{representative["name"]}`。正数为误差下降，均相对Round11。','', '|指标|历史改善|','|---|---:|']
    for k,v in representative['result']['comparison']['metric_gains'].items():lines.append(f'|{k}|{v:+.6f}%|')
    lines+=['', '|真实流量段|MAE改善|RMSE改善|MAPE改善|','|---|---:|---:|---:|']
    for r in representative['result']['bands']:lines.append('|'+r['name']+'|'+'|'.join(f'{r["gains"][k]:+.6f}%' for k in KEYS[:3])+'|')
    lines+=['','## 分段错位是否缓解','', '|门控类别概率|中段召回率|真实中段分为高段|Brier误差|','|---|---:|---:|---:|']
    for name,r in classification.items():lines.append(f'|{name}|{r["middle_recall_percent"]:.3f}%|{r["middle_routed_high_percent"]:.3f}%|{r["brier_mean"]:.6f}|')
    lines+=['', '这里只统计能够拟合概率层的后四个起点，包含重叠预测事件；分类更好不必然意味着五项预测误差同时更好。真正的门控使用软概率，上表argmax仅为解释分段错位。',
        '', '## 为什么单项收益不能直接相加','',
        'MAE倾向条件中位数，RMSE倾向条件均值；MAPE进一步偏重低流量，Masked只看阈值以上。这五种决策不一定指向同一个预测值。专项阈值下限能够改善Masked，却可能把真实低流量点抬得过高。门控必须在不知道真实未来分段时作选择，不能把各专项最优分数简单拼成一份CSV的成绩。',
        '六个区间仍是多轮使用的历史，且正式目标主要覆盖周六，历史回测主要为工作日；去一折检查和目标小区留出不能把这些历史变成新盲测。当前证据不能证明已追回官网名次。',
        '', '## 复现','',f'专项训练记录总时长{sum(r["seconds"] for r in training)/3600:.3f} GPU小时（不含42次旧成员恢复）；20组因果门控配置记录总时长{sum(r["seconds"] for r in screen["rows"]):.2f}秒；额外4组冠军诊断另见其各自seconds记录。',
        '先安装requirements.cpu.txt；完整归档已经包含prepared、全部候选预测、系数及结果。CPU核验与报告：','', '```text',
        'python portal_routes_20261031/round27_verify.py','python portal_routes_20261031/round27_report.py','```','',
        'GPU复训入口为round27_specialists.py；五任务、两种子会自动顺序训练。先将已有lstm目录改名保存，以免命中已完成记录；严格确定性运行验证另见gpu_verification.json。',
        '门控从头重训先保存并改名gates目录，然后运行round27_gate.py。原始源候选重建用round27_data.py，需要GPU环境中的PyTorch进行模块加载，但此准备步骤不做GPU训练。权重与源代码版本需使用同一归档；不合并不同赛道进程。']
    learning=OUT/'learning_diagnostic.json'
    if learning.exists():
        lines+=['','## 继续训练是否过拟合','',
            '对MAPE和Masked@100万，用每个起点相同的8个可见训练窗口比较300/600步权重，再比较其历史未来区间；两种子×六起点，每项12次。此诊断不用于重新调参。','',
            '|目标|训练误差下降但历史未来误差上升|','|---|---:|']
        for name,r in read(learning)['summary'].items():lines.append(f'|{name}|{r["train_better_future_worse"]}/{r["runs"]}|')
        lines+=['','这些事件支持继续训练存在过拟合风险；不能仅因为训练损失下降或GPU没有跑满就增加步数。所有原始检查点和诊断均保留。']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('REPORT27','selected',None if chosen is None else chosen['name'],'classification',classification,flush=True)

if __name__=='__main__':main()
