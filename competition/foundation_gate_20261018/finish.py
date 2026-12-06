"""Document frozen gate findings; do not refit or modify frozen sources."""
import csv
import gate as g
def main():
    root=g.ROOT;result=g.read(root/'runs/confirmation.json');audit=g.read(root/'runs/independent_audit.json')
    replay=g.read(root/'runs/replay_audit.json');exports=g.read(root/'runs/official_exports.json')
    assert audit['passed'] and replay['passed'];first=result['candidates'][0]
    official=next(x for x in exports['candidates'] if x['name']==first['name'])['official_csv']
    assert first['all']['eligible'] and first['all']['preferred']
    summary=dict(recommended=first['name'],baseline=g.c.BASE.relative_to(g.PROJECT).as_posix(),
        metric_gain_percent=first['all']['metric_gain_percent'],mean_gain_percent=first['all']['mean_gain_percent'],
        metric_wins=first['all']['metric_wins'],fold_wins=first['all']['fold_wins'],
        worst_single_deterioration_percent=first['all']['worst_single_deterioration_percent'],
        development_mean_gain_percent=first['development']['mean_gain_percent'],confirmation_mean_gain_percent=first['confirmation']['mean_gain_percent'],
        candidate_official_csv=official,bare_candidate_csv_is_auxiliary_only=True,
        coefficients=first['recipe']['coefficients'],gate=first['recipe']['gate'],all6_retention_passed=True,
        target_additional_one_percent_achieved=first['all']['mean_gain_percent']>=1.,
        post_confirmation_exploration=True,independent_blind_validation=False,
        protocol_sha256=g.c.sha(root/'protocol.json'),frozen_sha256=g.c.sha(root/'runs/frozen.json'),
        confirmation_sha256=g.c.sha(root/'runs/confirmation.json'),independent_audit_sha256=g.c.sha(root/'runs/independent_audit.json'),
        replay_manifest_sha256=g.c.sha(root/'replay_manifest.json'),replay_audit_sha256=g.c.sha(root/'runs/replay_audit.json'),
        source_gate_unchanged=True,other_candidate=result['candidates'][1]['name'],
        note='Recommendation is first DEV-frozen candidate, not a CONF-selected weight/threshold. Root decides publication/promotion; this agent did not publish.')
    g.write(root/'delivery_summary.json',summary)
    dev=g.read(root/'runs/development.json');rows=[]
    for r in dev['candidates']+dev['controls']:
        z=r['report'];rows.append(dict(name=r['name'],control=r['control'],threshold=r['gate']['threshold'],positive_only=r['gate']['positive_only'],
            excluded_metric=r['excluded_metric'],mean_gain_percent=z['mean_gain_percent'],metric_wins=z['metric_wins'],fold_wins=z['fold_wins'],
            worst_single_deterioration_percent=z['worst_single_deterioration_percent'],eligible=z['eligible'],valid=r['valid'],
            **{f'{k}_gain_percent':v for k,v in z['metric_gain_percent'].items()}))
    with (root/'runs/gate_ablation.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    per='\n'.join(f'| {k} | {v:.6f}% |' for k,v in summary['metric_gain_percent'].items())
    folds='\n'.join(f'| {v["origin"]} | {v["gain_percent"]:+.6f}% |' for v in first['all']['folds'])
    text=f'''# Toto 预测流量门控：2026-10-18

推荐本轮第一个DEV冻结候选 `{first['name']}`。相对最新底座 `accuracy_seed_next/runs/objective_blend/equal_average`，六折五指标平均相对误差下降 **{summary['mean_gain_percent']:.6f}%**，五项均值全部改善、5/6个区间整体改善，单项最大退步 **{summary['worst_single_deterioration_percent']:.6f}%**，低于2%。尚未达到额外1%的目标，但满足最新保留要求。

这是**看到上一轮联合方案确认折失败后开展的新探索**。所有历史窗口已反复曝光且重叠，不能称为独立盲测，也不能承诺官方隐藏测试同样提升。本轮协议先登记，开发折拟合后冻结至多两个候选，再一次性评估确认折；没有根据新确认成绩调阈值、换权重或手选小区模型。

| 指标 | 六折平均相对误差下降 |
|---|---:|
{per}

开发折平均下降 {summary['development_mean_gain_percent']:.6f}%，本轮确认折平均下降 {summary['confirmation_mean_gain_percent']:.6f}%。各区间整体变化（正为改善）：

| 起点行号 | 五指标平均改善 |
|---:|---:|
{folds}

第二个冻结候选 `{result['candidates'][1]['name']}` 得分几乎相同，保留作复核；推荐仍按DEV冻结顺序使用第一个，不因为确认折分数重新调权。

## 下载后先看与运行

先看 `delivery_summary.json`、`runs/confirmation.json`、`runs/independent_audit.json` 和 `runs/replay_audit.json`。正式格式文件是 `runs/final/{first['name']}/candidate_official.csv`，**289行×218列，timestamp第一列+217个Cell列**，SHA256 `{official['sha256']}`。原 `candidate.csv` 仅含217个数值列，是辅助文件，**不是官方模板格式**。

下载最新资源包后，在 `competition` 目录（本目录的上级）用CPU重放；若在GitHub仓库根目录运行，脚本路径前加 `competition/`：

```bash
python foundation_gate_20261018/predict_frozen.py --origin 1728 --output result.csv
```

输出路径必须不存在；`.csv`写官方格式，`.npy`写float64数组。入口只需要NumPy、标准库和 `replay_manifest.json` 绑定的精简文件，不需要Torch、预训练权重、训练CSV或开发搜索缓存。七个起点`576,720,864,1008,1152,1439,1728`全部重放差为0，最终官方CSV字节完全一致。运行时会检查全部21个二进制输入的哈希：旧底座7个NPY、Toto joint7个NPY、本候选7个NPY；另需Toto7个元数据JSON及清单绑定的源码/协议JSON。后两类为Git文件。旧底座在之前latest包中保留复用。

## 配方与实验边界

令b为当前底座的预测，q为Toto-2.0-1B原量纲、576点上下文、217小区联合输入的0.5分位预测。本轮选中公式是：

```text
p = 1.0032131000782567 * b
    + 0.5434514105979565 * (b / (b + 1000000)) * (q - b)
```

预测流量较低时减少Toto修正幅度，较高时增加；门控完全基于预测b，不读取未来真实流量。另一个独立Toto单变量0.3分位专家的权重精确为0，精简重放包不需要它。cal与门控共同冻结；不能把这个结果解释为Toto单独预测优于底座。

固定矩阵：uniform、门控阈值30万/100万×作用于全部修正/仅正向修正，共5种。positive-only下负向修正保持原样。每种配六组预先指定指标约束：保护五项均值，或五个不同四项子集。两专家权重非负、总和≤0.6，cal∈[-0.01,0.01]，正则0.01，逐开发折单指标退步≤2%。共30次拟合及6个匹配校准对照，全部见 `runs/development.json` 和 `runs/gate_ablation.csv`。

选择器沿用登记的严格实际2%比较；少数更高DEV均值行的单项退步为2%加约1e-9个百分点，被判为不合格。这是数值边界，不应夸大成有意义的风险差异；没有据此修改已登记选择规则或查看那些行的CONF。另一些高均值行只改善三项，也未进入冻结候选。

`gate.py`和协议在DEV前固定，之后未修改。新增 `export_official.py`修正导出格式，`predict_frozen.py`提供紧凑重放，二者没有改变配方。独立审计复算36个DEV拟合、两个候选全部七起点、五指标、Toto输入前缀不变性及第289步时间映射。重载使用已有固定缓存，没有重新运行完整预训练神经网络；模型原始来源与因果检查沿用各自绑定记录。本轮只使用CPU。

## 完整复现

保留冻结资料时可运行 `python foundation_gate_20261018/audit.py` 做完整独立复算。`gate.py register/verify_dev/search/freeze/evaluate`是初次实验执行链，现有冻结文件保护禁止覆盖；要从头重复，需在独立工程副本中归档本轮输出，并保留协议及来源哈希。不得拿CONF继续扩展阈值搜索。

本目录没有自动提交比赛或发布GitHub。发布与默认候选升级由主流程操作。未知`.!!!`、缓存和连接辅助不进入交付清单。
'''
    (root/'README.md').write_text(text,encoding='utf-8')
    files={p.relative_to(root).as_posix():dict(sha256=g.c.sha(p),bytes=p.stat().st_size) for p in sorted(root.rglob('*'))
        if p.is_file() and p.name!='manifest.json' and not any(x.startswith('.!!!') or x=='__pycache__' for x in p.relative_to(root).parts)}
    g.write(root/'manifest.json',dict(files=files,total_bytes=sum(x['bytes'] for x in files.values()),
        recommended_official_csv=official['path'],protocol_sha256=g.c.sha(root/'protocol.json'),frozen_sha256=g.c.sha(root/'runs/frozen.json'),
        excluded=['.!!!*','__pycache__','manifest.json itself']))
    print('DELIVERED',first['name'],len(files),'files',flush=True)
if __name__=='__main__':main()
