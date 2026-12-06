"""Recalculate frozen follow-up metrics and assemble an honest, portable handoff."""
import csv, platform
from pathlib import Path
import numpy as np
import diverse_run as run
b=run.b;ROOT=run.ROOT


def main():
    frozen=b.read(ROOT/'runs/frozen.json');conf=b.read(ROOT/'runs/confirmation.json')
    assert frozen['source_sha256']==b.sha(ROOT/'diverse_run.py')
    assert conf['frozen_sha256']==b.sha(ROOT/'runs/frozen.json')
    assert frozen['protocol_sha256']==b.sha(ROOT/'protocol.json')
    training=b.read(ROOT/'runs/training.json');assert len(training)==21
    assert all(r['reload_exact'] for r in training)
    assert all(r['dev_cache_max_difference']==0 for r in training if r['origin'] in b.DEV)
    data=b.Data();table=[];checks=[];results=[]
    for recipe in frozen['selected']:
        ps={}
        for origin in b.ALL:
            folder='development' if origin in b.DEV else 'confirmation'
            path=ROOT/f'runs/{folder}/{recipe["name"]}/{origin}.npy'
            saved=np.load(path);rebuilt=run.predict(recipe,origin)
            np.testing.assert_allclose(saved,rebuilt,rtol=1e-12,atol=1e-8)
            checks.append({'name':recipe['name'],'origin':origin,'maximum_reload_difference':float(np.abs(saved-rebuilt).max())});ps[origin]=rebuilt
        result=b.report(ps,b.ALL)
        assert result==next(x['all_six'] for x in conf['results'] if x['name']==recipe['name'])
        results.append({'name':recipe['name'],'metrics':result})
        for row in result['folds']:
            for reference in ['baseline','tradeoff']:
                r={'name':recipe['name'],'origin':row['origin'],'timestamp':str(data.timestamps[row['origin']]),'reference':reference,'wins':row[reference]['wins'],
                   'mean_gain_percent':row[reference]['mean_gain_percent']}
                r.update(dict(zip(b.METRICS,100*(1-np.array(row[reference]['ratios'])))));table.append(r)
        prediction=run.predict(recipe,1728)
        assert prediction.shape==(289,217) and np.isfinite(prediction).all() and (prediction>=0).all()
        final=ROOT/f'runs/final_predictions/{recipe["name"]}.npy';final.parent.mkdir(parents=True,exist_ok=True);np.save(final,prediction)
    with (ROOT/'runs/metric_gains.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    screen=b.read(ROOT/'runs/screen.json')
    summary={'configurations':12,'development_dual_five':sum(x['dual_five'] for x in screen),
        'all_six_dual_five':[x['name'] for x in results if x['metrics']['dual_five']],
        'all_six_baseline_five':[x['name'] for x in results if x['metrics']['baseline']['all_five']],
        'all_six_baseline_four':[x['name'] for x in results if x['metrics']['baseline']['four_each']],
        'gpu_hours':0,'tree_training_wall_seconds':sum(x['seconds'] for x in training),'meta_fit_wall_seconds':sum(x['seconds'] for x in screen),
        'training_records':21,'dev_cache_verifications':9,'reload_checks':checks,'metrics_recalculation_identical':True,
        'first_round_unchanged':True,'historical_windows_repeatedly_exposed':True,'independent_holdout':False,
        'submitted':False,'default_replaced':False,'results':results}
    sensitivity=ROOT/'runs/seed_sensitivity.json'
    if sensitivity.exists():summary['seed_sensitivity']=b.read(sensitivity)
    b.write(ROOT/'runs/handoff.json',summary)
    lines=['# 不同树目标的有限后续融合实验','',
        '这是首轮之后另行登记的 12 配置实验，检验不同树训练目标是否产生互补误差方向。首轮 24 配置及其冻结记录没有修改。本轮仍使用已反复曝光、相互重叠的历史窗口，不是独立盲测。','',
        f'开发折双基准五项全胜：{summary["development_dual_five"]}/12；六折均对原强基准五项全胜：{len(summary["all_six_baseline_five"])} 个；六折均对双基准五项全胜：{len(summary["all_six_dual_five"])} 个；对原基准每折至少四项改善的回退候选：{len(summary["all_six_baseline_four"])} 个。','',
        '| 冻结候选 | 相对原强基准平均改善 | 相对上轮候选平均改善 | 原基准最差单项改善 | 原基准每折改善项数 |','|---|---:|---:|---:|---|']
    for item in results:
        m=item['metrics'];wins=', '.join(f'{r["origin"]}:{r["baseline"]["wins"]}' for r in m['folds'])
        lines.append(f'| {item["name"]} | {m["baseline"]["mean_gain_percent"]:.5f}% | {m["tradeoff"]["mean_gain_percent"]:.5f}% | {m["baseline"]["weakest_gain_percent"]:.5f}% | {wins} |')
    lines += ['', '负的“最差单项改善”表示退步。平均值是五项相对误差比值的平均，不是官方综合分。是否合格看每折各指标，不能仅看总平均。完整表在 `runs/metric_gains.csv`。','',
        '## 固定实验设计','',
        '- 树目标：线性空间 L1、线性空间五指标平滑损失、对数空间 0.4 分位数；叶数 7/15；均取第 150 棵树预测。',
        '- 融合结构：3 个负载档或 5 个平滑负载档；固定正则 0.03；同时加入原周期 LSTM 分支及平滑校准。',
        '- DEV 起点为 720、864、1008。优化每折每指标相对两基准较小误差的最小改善幅度；没有读确认标签来拟合。',
        '- 按开发最弱收益冻结最多 3 个不同树分支，再重训 DEV 精确核对缓存；之后独立训练 576、1152、1439、1728 起点，只执行一次确认。',
        '- 树特征与标签严格由起点前已兑现的历史构造；原参数、权重和自定义损失来自原 `fusion_next/trees.py`。每次训练 300 棵树以保持原过程一致，保存/推理使用前 150 棵。',
        '- 所有辅助预测偏离、混合权重与校准系数继续使用首轮界限。没有根据确认结果重新调权、缩放或选另一个叶数。','',
        f'9 个 DEV 树重训与旧缓存最大差全部为 0；21 个树权重重载逐位一致；6 折融合重建及指标复算通过。累计树训练阶段 CPU 墙钟时间 {summary["tree_training_wall_seconds"]:.2f} 秒，元融合拟合 {summary["meta_fit_wall_seconds"]:.2f} 秒，GPU 用量 0。这些时间不含外部模型历史预训练/已有缓存生成成本。','',
        '## 复现与读取','',
        '保持原目录结构。本目录位于 `fusion_balanced/followup_diverse`，读取同级旧工程和上级 `balanced.py`，版本在 `environment.json`，全部源码/数据/输入缓存哈希在 `protocol.json` 与 `manifest.json`。','',
        '```bash',
        '# 已有结果的重载及汇总',
        'python diverse_handoff.py',
        '# 初次执行过程；register/freeze/confirm 拒绝覆盖已有结果',
        '# python diverse_run.py register',
        '# python diverse_run.py search',
        '# python diverse_run.py freeze',
        '# python cpu_runner.py train',
        '# python cpu_runner.py confirm','```','',
        'Windows 下 LightGBM 原生 model_file 读取中文路径曾失败，独立 `cpu_runner.py` 用 Python UTF-8 读取相同文本后传入 model_str。仅修复 I/O；冻结的 `diverse_run.py`、选择和系数未改。记录在 `runs/windows_path_repair.json`。','',
        '`runs/frozen.json` 包含系数和排序依据；`runs/confirmation.json` 保存唯一一次确认；`runs/trees/<分支>/<起点>/model.txt` 为树权重。`runs/development/`、`runs/confirmation/` 和 `runs/final_predictions/` 提供所有冻结预测。正式起点 npy 是研究输出，其合格状态必须依据上表，不自动提交比赛。','',
        '接口：`diverse_run.predict(recipe, origin)`，其中 recipe 来自 frozen.json 的 selected。预测只重用已冻结缓存和权重结果，不触发模型重训。',
        '算法目标和权重实现依据现有可复现代码；[LightGBM 官方参数文档](https://lightgbm.readthedocs.io/en/stable/Parameters.html)解释 regression_l1 与 quantile 目标。未宣称发明新树算法。']
    if sensitivity.exists():
        lines += ['', '## 固定配方的种子敏感性', '',
            '确认后仅替换已存在的周期 LSTM 种子，树与系数不变，未据此重新选择种子或配方。seed42 仍是原冻结候选。', '',
            '| LSTM 种子 | 六折平均改善：原强基准 | 最弱单项改善 | 每折五项 | 每折至少四项 |',
            '|---|---:|---:|---|---|']
        for r in b.read(sensitivity)['results']:
            m=r['baseline'];lines.append(f'| {r["seed"]} | {m["mean_gain_percent"]:.6f}% | {m["weakest_gain_percent"]:.6f}% | {m["all_five"]} | {m["four_each"]} |')
        lines += ['', '五项全胜的最小余量很小，其他种子存在轻微单项退步，因此不能把 seed42 的结果描述为多种子稳定五项全胜。此表是敏感性审计，不是新一轮选择。']
    (ROOT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    manifest={str(p.relative_to(ROOT)):b.sha(p) for p in sorted(ROOT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='manifest.json'}
    b.write(ROOT/'manifest.json',manifest)
    print('HANDOFF',summary['all_six_dual_five'],summary['all_six_baseline_five'],summary['all_six_baseline_four'],flush=True)


if __name__=='__main__':main()
