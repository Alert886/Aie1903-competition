"""Export the requested equal-seed alternative and document exact, bounded claims."""
import numpy as np
import pandas as pd
import bridge_confirm as c
b=c.b;ROOT=c.ROOT;known=c.known


def main():
    frozen=b.read(ROOT/'runs/frozen.json');conf=b.read(ROOT/'runs/confirmation.json');audit=b.read(ROOT/'runs/seed_sensitivity.json')
    reload=b.read(ROOT/'runs/weight_reload_cpu_all_seeds.json')
    assert conf['frozen_sha256']==b.sha(ROOT/'runs/frozen.json')==audit['frozen_sha256']
    name='smooth64_q45@150_g5_p0.01'
    selected=next(r for r in audit['results'] if r['name']==name and r['seed']=='equal_average_diagnostic_only')
    prediction=np.load(ROOT/f'runs/seed_predictions/{name}/equal_average/1728.npy');data=b.Data()
    assert prediction.shape==(289,217) and np.isfinite(prediction).all() and (prediction>=0).all()
    target=ROOT/'runs/final_predictions/q45_three_seed_equal_average.csv'
    if not target.exists():
        frame=pd.DataFrame(prediction,columns=data.columns);frame.insert(0,'timestamp',data.timestamps[1728:]);frame.to_csv(target,index=False)
    loaded=pd.read_csv(target,parse_dates=['timestamp'])
    assert loaded.columns.tolist()==['timestamp',*data.columns] and loaded.shape==(289,218)
    assert pd.DatetimeIndex(loaded.timestamp).equals(data.timestamps[1728:]);np.testing.assert_allclose(loaded[data.columns],prediction,rtol=1e-14,atol=1e-8)
    cpu=ROOT/'runs/final_predictions/q45_three_seed_equal_average_cpu.csv'
    cpu_values=pd.read_csv(cpu)[data.columns].to_numpy();np.testing.assert_allclose(cpu_values,prediction,rtol=3e-4,atol=1)
    csv_record={'path':str(target.relative_to(ROOT)),'sha256':b.sha(target),'shape':[289,218],'column_order_valid':True,'timestamps_valid':True,'finite_nonnegative':True,
        'cpu_reproduction_path':str(cpu.relative_to(ROOT)),'cpu_sha256':b.sha(cpu),'maximum_cpu_difference':float(abs(cpu_values-prediction).max())}
    summary={'status':'Retain equal-seed bridge as an explicitly labelled four-mean-metric alternative; current quantile15 default remains unchanged.',
        'name':name,'seeds':[42,1903,2026],'aggregation':'Arithmetic mean of each frozen per-seed bridge prediction after bounding; not mean raw pure forecasts before bounding.',
        'selection_note':'Equal-seed output comes from the previously arranged fixed-coefficient sensitivity check. Root requested retaining it as a four-metric alternative. No pure architecture/checkpoint, DEV main seed, bridge coefficients or current-base seed were reselected.',
        'reference_seed':'Current quantile15 stays fixed seed42. Only newly added pure-LSTM seeds change.',
        'current':selected['current'],'strong':selected['strong'],'folds':selected['folds'],'versus_mean_options':selected['versus_mean_options'],
        'csv':csv_record,'seed_stability':audit['results'],'missing':audit['missing'],
        'reload_records':len(reload['records']),'maximum_weight_reload_difference':max(r['maximum_bridge_reload_difference'] for r in reload['records']),
        'prefix_checks':sum(r['prefix_invariant'] for r in reload['records']),'training_runs':0,'gpu_hours':0,
        'all_history_previously_exposed':True,'independent_holdout':False,'old_default_changed':False,'competition_submitted':False,
        'frozen_sha256':b.sha(ROOT/'runs/frozen.json'),'source_sha256':b.sha(__file__)}
    b.write(ROOT/'runs/handoff.json',summary);b.write(ROOT/'runs/csv_validation.json',csv_record)
    lines=['# 新纯 LSTM 与当前方案桥接：保留四项均值改善备选','',
        f'三种子等权桥接相对当前 quantile15 的六折平均误差下降 **{selected["current"]["mean_gain_percent"]:.6f}%**，{selected["current"]["improved_origins"]}/6 个区间平均改善，四项指标的六折均值改善；MAPE 均值退步。相对强原基准平均下降 **{selected["strong"]["mean_gain_percent"]:.6f}%**，五项六折均值均改善。它是四项备选，不是五项全面升级，当前默认方案保持不变。','',
        '## 五项均值','',
        '| 指标 | 相对当前 quantile15 改善 | 相对强原基准改善 |','|---|---:|---:|']
    for metric in b.METRICS:lines.append(f'| {metric} | {selected["current"]["metric_gain_percent"][metric]:+.9f}% | {selected["strong"]["metric_gain_percent"][metric]:+.9f}% |')
    lines += ['',f'相对当前最大单折单指标退步 **{100*(selected["current"]["worst_metric_ratio"]-1):.6f}%**，在原 2% 界限内。MAE/M3 均值改善很小，其他随机种子不全都改善这两项，因此不能声称稳健的四项或五项全面胜出。','',
        '| 起点 | 相对当前五指标平均改善 | 相对当前改善项数 | 相对强原基准平均改善 |','|---|---:|---:|---:|']
    for fold in selected['folds']:lines.append(f'| {fold["origin"]} | {fold["current"]["mean_gain_percent"]:+.9f}% | {fold["current"]["improved_metrics"]}/5 | {fold["strong"]["mean_gain_percent"]:+.9f}% |')
    lines += ['', '## 与平均优先取舍候选比较','', '| mean 候选 | 桥接相对它的平均改善 | 桥接改善指标均值数 | 桥接改善区间数 |','|---|---:|---:|---:|']
    for key,metrics in selected['versus_mean_options'].items():lines.append(f'| {key} | {metrics["mean_gain_percent"]:+.9f}% | {metrics["improved_mean_metrics"]}/5 | {metrics["improved_origins"]}/6 |')
    lines += ['', '桥接比最大的平均收益方案整体误差更高，但 MAE/RMSE/M3 更好；它们代表不同取舍，不能据此挑每个小区或区间的赢家再拼接。','',
        '## 三种子与独立纯模型的边界','',
        '原先计划并经根线程授权执行的固定系数多种子敏感性结果中，三种子等权作为四项备选单独保留。不是重新选择 DEV 主模型：纯模型的架构、150 步权重选择、桥接系数以及原 seed42 主方案都未改变。current quantile15 底座也固定 seed42，只替换新增纯模型的 42/1903/2026 种子。先对每个种子作有界桥接再平均，不能先平均纯模型原始预测再截断。','',
        '| 桥接模型 | pure 种子 | 相对当前平均改善 | 改善指标均值数 | 改善区间数 |','|---|---|---:|---:|---:|']
    for row in audit['results']:lines.append(f'| {row["name"]} | {row["seed"]} | {row["current"]["mean_gain_percent"]:+.9f}% | {row["current"]["improved_mean_metrics"]}/5 | {row["current"]["improved_origins"]}/6 |')
    lines += ['', 'absolute 模型只有 seed42 的六折缓存，没有 1728 或其他种子的权重；因该桥接未满足四项均值改善，没有为其额外补训，不提供缺失的最终 CSV，也不造三种子结论。','',
        '## 实验和验证','',
        '- 在读取新纯模型前先登记 8 配置：两个独立冻结纯模型 × 3/5 预测负载档 × 正则 0.01/0.1。仅 DEV=720/864/1008 拟合桥接；每模型冻结一个，再获根线程授权后只做一次 CONF=576/1152/1439。',
        '- 纯模型只用比赛原始数据训练，没有基础大模型教师信号。桥接后的整体仍依赖当前基础模型融合，不能称完全自主训练系统。',
        '- 全历史窗口之前已反复曝光并重叠，此确认不是盲测。“平均改善”是五项相对误差比值平均下降，不是官方综合分。',
        f'- {summary["reload_records"]} 个模型/起点/种子 CPU 保存权重重载通过，{summary["prefix_checks"]} 项未来数据扰动/289步季节相位/重复重载检查通过。CPU/GPU正常舍入导致桥接最大差 {summary["maximum_weight_reload_difference"]:.6f} 流量单位，按 rtol=3e-4、atol=1 核验。',
        '- 当前 quantile15 的辅助树/cycle 与新增 pure LSTM均从保存权重重建；强原基准预测使用经校验缓存，不在此重跑基础大模型。',
        '- 整轮桥接只使用 CPU 和既有权重/预测，新增训练次数与 GPU 用量均为 0。没有根据确认或种子结果再拟合系数。','',
        '## 运行','',
        '保持同级原工程目录布局，使用既有兼容 Python 环境。读取模型路径按当前工程解析，仍校验原SHA256；最初本机绝对路径问题的旧源码快照及27个预测一致验证留在 source_snapshots/ 与 runs/path_repair.json，不改变冻结算法。','',
        '```bash',
        '# CPU完整三种子权重重载并导出；输出文件必须尚不存在',
        'python bridge_predict.py predict --seed mean --out my_four_metric_bridge.csv',
        '# 原冻结seed42桥接',
        'python bridge_predict.py predict --seed 42 --out my_seed42_bridge.csv',
        '# 核验全部已有模型、种子与起点',
        'python bridge_predict.py verify',
        '# 重新检查CSV并重建本说明和清单',
        'python build_handoff.py','```','',
        '建议保留的三种子等权 CSV：`runs/final_predictions/q45_three_seed_equal_average.csv`。',
        f'SHA256：`{csv_record["sha256"]}`。289 行 ×（时间戳+217列），时间戳/列序/有限非负/CSV重读已检验。CPU重建CSV与该文件最大差 {csv_record["maximum_cpu_difference"]:.6f}，符合跨设备数值容差。','',
        '机器可读结果在 runs/handoff.json；双基准逐折五指标在 runs/metric_gains.csv；固定配方在 runs/frozen.json；确认授权与输入哈希为 confirmation_authorization.json、confirmation_inputs.json；整个清单在 manifest.json。旧默认保留，未提交比赛。']
    (ROOT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    manifest={str(p.relative_to(ROOT)):b.sha(p) for p in sorted(ROOT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='manifest.json'}
    b.write(ROOT/'manifest.json',manifest)
    print('FOUR_METRIC_CSV',csv_record,flush=True)
    print('CURRENT',selected['current'],'STRONG',selected['strong'],flush=True)


if __name__=='__main__':main()
