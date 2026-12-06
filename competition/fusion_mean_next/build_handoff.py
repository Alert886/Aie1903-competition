"""Document confirmed trade-offs without changing any frozen recipe."""
import mean_run as run
b=run.b;ROOT=run.ROOT


def main():
    conf=b.read(ROOT/'runs/confirmation.json');seeds=b.read(ROOT/'runs/seed_sensitivity.json');reload=b.read(ROOT/'runs/weight_reload_cpu.json')
    screen=b.read(ROOT/'runs/screen.json')
    assert conf['frozen_sha256']==b.sha(ROOT/'runs/frozen.json')
    main=[r for r in seeds['results'] if r['seed']==42]
    summary={'status':'Mean-improving trade-offs only: no frozen candidate improves four or five mean metrics versus the upgraded current quantile15 reference.',
        'current_reference':run.CURRENT,'previous_strong_reference':'fusion_frontier final_models',
        'all_configurations':24,'frozen_count':len(main),'training_runs':0,'gpu_hours':0,'cpu_meta_fit_wall_seconds':sum(r['seconds'] for r in screen),
        'current_mean_rule_candidates':[r['name'] for r in main if r['eligible_mean_rule']],
        'current_five_mean_candidates':[r['name'] for r in main if r['current']['mean_improved_metric_count']==5],
        'current_four_mean_candidates':[r['name'] for r in main if r['current']['mean_improved_metric_count']>=4],
        'seed42_cached_reload_exact':all(r['maximum_reload_difference']==0 for r in seeds['seed42_reload_checks']),
        'cpu_saved_weight_reload_maximum_absolute_difference':max(r['maximum_absolute_difference'] for r in reload['records']),
        'cpu_reload_scope':reload['scope'],'exports':seeds['exports'],'results':main,
        'historical_windows_repeatedly_exposed':True,'independent_holdout':False,'old_default_changed':False,'submitted':False}
    b.write(ROOT/'runs/handoff.json',summary)
    lines=['# 平均指标优先的后续融合：有收益，也有明确代价','',
        '当前主对照是已经升级的 quantile15 融合（`log_quantile40_l15_n150_joint5`），不是更早的弱模型。本轮固定 24 配置、冻结 3 个后只复验一次；三个候选都提高相对当前的平均误差表现，但没有一个同时改善相对当前的四项或五项六折均值。应作为单列取舍候选，不能称全面升级。旧默认方案没有改变。','',
        '| 冻结配方 | 相对当前平均改善 | 相对强原基准平均改善 | 当前改善区间数 | 当前改善指标均值数 | 相对当前最大单项退步 |',
        '|---|---:|---:|---:|---:|---:|']
    for r in main:
        c=r['current'];s=r['strong'];lines.append(f'| {r["name"]} | {c["mean_gain_percent"]:.6f}% | {s["mean_gain_percent"]:.6f}% | {c["improved_origins"]}/6 | {c["mean_improved_metric_count"]}/5 | {100*(c["worst_metric_ratio"]-1):.6f}% |')
    lines += ['', '## 五项六折均值的具体变化（正数为改善）','', '| 配方 | 比较对象 | MAE | RMSE | MAPE | M3 | M6 |','|---|---|---:|---:|---:|---:|---:|']
    for r in main:
        for ref in ['current','strong']:
            values=' | '.join(f'{r[ref]["metric_gain_percent"][k]:+.6f}%' for k in b.METRICS)
            lines.append(f'| {r["name"]} | {ref} | {values} |')
    lines += ['', '最大平均改善方案主要获得 MAPE、M6 的收益，相对当前的 MAE、RMSE、M3 均值退步。两个较小方案相对当前改善三项均值，MAE、M3 均值退步。相对更早强原基准的五项均值均改善不能替代相对当前的比较。','',
        '## 固定配方种子敏感性','',
        '替换 cycle LSTM 种子时，当前 quantile15 基础预测中同一个 cycle 分支也同步替换，避免只替换外层分支而低估随机种子影响。所有权重、树、系数保持不变；评价对照仍固定 seed42。等权预测仅为诊断，没有据此改选种子。','',
        '| 配方 | 种子 | 相对当前平均改善 | 当前改善区间数 | 当前改善指标均值数 |','|---|---|---:|---:|---:|']
    for r in seeds['results']:lines.append(f'| {r["name"]} | {r["seed"]} | {r["current"]["mean_gain_percent"]:.6f}% | {r["current"]["improved_origins"]}/6 | {r["current"]["mean_improved_metric_count"]}/5 |')
    lines += ['', '最大平均方案三个种子均在六折平均改善，但仍只有两项指标均值优于当前。较小的 two_tree_cycle_3_p0.1 在另外两个种子中只改善 2/6、3/6 个区间，不能称多数区间改善稳定。','',
        '## 方法与边界','',
        '- 6 种结构 × 正则 0、0.001、0.01、0.1，共 24 配置。原始分支为已冻结 quantile15、linearL1、logL1 树及 cycle LSTM，使用 3 负载档或 5 平滑帽函数。',
        '- 以当前融合为锚点，学习小幅有界带符号修正；每个分支权重限制 [-0.15,0.25]，校准 [-0.04,0.04]，分支对数偏离截断 ±log(1.5)。负权重仅微调已有预测，未使用未来真实标签作为特征。',
        '- 仅使用 DEV=720/864/1008 拟合；目标为五项相对当前误差的平均，约束五项开发均值均不退，以及相对当前/强原基准单折单项退步不超过 2%。冻结最多 3 个后只评一次 CONF=576/1152/1439。',
        '- 开发五项均值约束并未在确认折完整保住；以上结果原样保留，没有看确认结果后缩放、改权或再选未冻结配置。',
        '- 所有历史窗口已反复曝光且重叠，不是独立盲测；“平均改善”是五项相对误差平均下降，非官方综合分。',
        f'- 元融合拟合 CPU 墙钟时间约 {summary["cpu_meta_fit_wall_seconds"]:.2f} 秒。没有新模型训练和 GPU 消耗；不含先前生成模型权重、基础预测缓存的成本。','',
        '## 运行与交付','',
        '保持同级旧工程目录布局。完整依赖版本在 environment.json。protocol.json 预登记所有预测输入哈希（含三种子）、参数结构与筛选规则；manifest.json 为交付清单。','',
        '```bash',
        '# 复算交付说明',
        'python build_handoff.py',
        '# CPU 从辅助树/cycle LSTM保存权重重建，检验全部7个起点',
        'python reconstruct.py verify',
        '# 显式导出平均优先取舍方案；输出文件必须不存在',
        'python reconstruct.py predict --name three_tree_cycle_5_p0.0 --out my_tradeoff.csv',
        '# 初次研究命令顺序；登记/冻结/确认/种子审计拒绝覆盖',
        '# python mean_run.py register',
        '# python mean_run.py search',
        '# python mean_run.py freeze',
        '# python mean_run.py confirm',
        '# python mean_audit.py','```','',
        '`reconstruct.py` 在 CPU 上重载三棵辅助树与 cycle LSTM，再重建当前 quantile15 和新融合；强原基准使用已校验预测缓存，不重跑基础大模型。树输出与原缓存精确一致。CPU/GPU LSTM 存在正常舍入差异，最终预测最大差约 3.45 流量单位，通过 rtol=2e-4、atol=1 的逐值检查；缓存配方重载本身最大差为 0。首次核验遇到旧工程同名 neural 模块遮蔽，改为独立模块别名按路径加载正确源码，未修改任何冻结代码/权重。','',
        'runs/confirmation.json 和 runs/metric_gains.csv 保存双基准逐区间结果；runs/seed_sensitivity.json 保存三种子；runs/weight_reload_cpu.json 保存实际权重 SHA256 与重载误差。runs/csv 中三个 CSV 均为 289 行、时间戳加 217 列、有限非负，已重读验证。它们明确标记取舍候选，没有自动提交比赛。','',
        '参考方法动机沿用前轮的一般损失预测融合与不同目标树误差互补；这是标准有约束优化的应用，不声称发明新算法。']
    (ROOT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    files={str(p.relative_to(ROOT)):b.sha(p) for p in sorted(ROOT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='manifest.json'}
    b.write(ROOT/'manifest.json',files)
    print('HANDOFF',summary['status'],len(files),'files',flush=True)


if __name__=='__main__':main()
