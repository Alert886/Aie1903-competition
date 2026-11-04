"""Compare standalone experts on identical Cell30 targets. No fitting or selection."""
from pathlib import Path
import numpy as np
import pandas as pd
from round33_protocol import ROOT, ALL, OUTER, H, METRICS, data, anchor, metrics, evaluate, read, write, sha
from round34_gates import point_decisions

OUT = ROOT.parent/'round34_cell30_experts_20261103'
DEST = OUT/'independent'


def main():
    y, train, template = data()
    pool = {'early_rebuilt': anchor()}
    provenance = {}

    def register(name, loader, description):
        pool[name] = {}
        provenance[name] = {'description': description, 'sources': []}
        for o in ALL:
            p, path = loader(o)
            assert p.shape == (H, 30) and np.isfinite(p).all() and (p >= 0).all(), (name, o)
            pool[name][o] = p
            provenance[name]['sources'].append({'origin': o, 'path': str(path.relative_to(ROOT.parent)), 'sha256': sha(path)})

    for name, folder in [('round11', 'round11_cell30_20261102/selected'),
                         ('round30', 'round30_cell30_dual_20261103/decisions/timesfm_log_mae0.25_mix0.25')]:
        def loader(o, folder=folder):
            p = ROOT.parent/folder/f'prediction_{o}.npy'
            return np.load(p), p
        register(name, loader, 'Frozen fusion comparator; not a standalone expert')

    names = ['timesfm_raw', 'timesfm_log', 'chronos_log', 'toto', 'pure_lstm_3seeds']
    for j, name in enumerate(names):
        def loader(o, j=j):
            p = ROOT.parent/f'round25_cell30_20261103/prepared/{o}.npz'
            return np.load(p)['p'][..., j], p
        register(name, loader, 'Three LSTM seeds averaged; same architecture, NOT one checkpoint' if j == 4 else 'Native median; independent model without fusion calibration')
    for seed in [42, 1903, 2026]:
        def loader(o, seed=seed):
            p = ROOT/f'runs/cell30/generalization_20261101/larger/s{seed}/{o}/prediction250.npy'
            if not p.exists():
                assert o == 1728
                p = ROOT.parent/f'pure_selection_20261101/completion_local/cell30/s{seed}/prediction.npy'
            return np.load(p), p
        register(f'pure_lstm_s{seed}', loader, 'One independently trained LSTM checkpoint per origin; epoch 250')
    for o in ALL:
        np.testing.assert_allclose(pool['pure_lstm_3seeds'][o], np.mean([pool[f'pure_lstm_s{s}'][o] for s in [42,1903,2026]], axis=0), rtol=1e-6)

    def chronos_raw(o):
        p = ROOT.parent/f'round27_cell30_20261103/recovery/inputs_{o}.npz'
        return np.load(p)['chronos'], p
    register('chronos_raw_early', chronos_raw, 'Original raw-space Chronos component, preserved upstream predictions')

    for model in ['timestral', 't0gamma']:
        for recipe in ['raw_joint_clock', 'log_joint_clock', 'raw_uni_clock']:
            for decision in ['median', 'integral']:
                def loader(o, model=model, recipe=recipe, decision=decision):
                    folder = OUT/f'foundation/{model}/{recipe}/{o}'
                    p = folder/'quantiles.npy'; meta = read(folder/'complete.json')
                    assert meta['origin'] == o and meta['prefix_invariance'] and meta['context'] == o
                    assert meta['source_sha256'] == sha(ROOT/'round34_foundation.py')
                    return point_decisions(np.load(p), np.array(meta['levels']))[decision], p
                register(f'{model}_{recipe}_{decision}', loader,
                         'Independent model; median point forecast' if decision == 'median' else
                         'Independent model; approximate mean by quantile integration with constant endpoint tails, NOT a cross-model mixture')

    DEST.mkdir(exist_ok=True); (DEST/'csv').mkdir(exist_ok=True)
    rows, folds, bands, differences, results = [], [], [], [], {}
    yy = np.concatenate([y[o:o+H] for o in OUTER])
    bp = np.concatenate([pool['early_rebuilt'][o] for o in OUTER])
    r30p = np.concatenate([pool['round30'][o] for o in OUTER])
    for name, ps in pool.items():
        e = evaluate(y, ps, pool['early_rebuilt']); r = evaluate(y, ps, pool['round30'])
        results[name] = {'vs_early': e, 'vs_round30': r}
        row = {'model': name, **e['pooled_metrics'], 'dual_wins_vs_early': e['both_metric_fold_wins']}
        row.update({f'gain_vs_early_{k}_pct': v for k, v in e['pooled_gains'].items()})
        row.update({f'gain_vs_round30_{k}_pct': v for k, v in r['pooled_gains'].items()})
        rows.append(row)
        for i, o in enumerate(OUTER):
            folds.append({'model': name, 'origin': o, 'start': str(train.iloc[o,0]),
                          **dict(zip(METRICS, e['scores'][i])),
                          **{f'gain_vs_early_{k}_pct': v for k,v in zip(METRICS,e['fold_gains'][i])}})
        pp = np.concatenate([ps[o] for o in OUTER])
        for lo, hi in [(0,3e5),(3e5,1e6),(1e6,float('inf'))]:
            mask = (yy >= lo)&(yy < hi)
            scores = metrics(yy[mask],pp[mask]); base = metrics(yy[mask],bp[mask])
            bands.append({'model':name,'true_flow_band':f'{lo:g}-{hi:g}','count':int(mask.sum()),
                          'MAE':scores[0],'RMSE':scores[1],
                          'MAE_gain_pct':100*(1-scores[0]/base[0]),'RMSE_gain_pct':100*(1-scores[1]/base[1])})
        delta = ps[1728]-pool['round30'][1728]
        differences.append({'model': name, 'forecast_MAD_vs_round30': float(abs(delta).mean()),
                            'forecast_mean_signed_difference': float(delta.mean()),
                            'residual_correlation_with_round30':float(np.corrcoef((pp-yy).ravel(),(r30p-yy).ravel())[0,1])})
        frame = template.copy(); frame.iloc[:,1:] = ps[1728]
        path = DEST/'csv'/f'cell30_{name}_R34.csv'; frame.to_csv(path,index=False,float_format='%.10f')
        check = pd.read_csv(path)
        assert check.columns.tolist() == template.columns.tolist() and check.shape == (H,31)
        assert check.iloc[:,0].equals(template.iloc[:,0])
        np.testing.assert_allclose(check.iloc[:,1:].to_numpy(),ps[1728],rtol=1e-10,atol=1e-8)
    for name, items in [('comparison',rows),('per_fold',folds),('flow_bands',bands),('prediction_differences',differences)]:
        pd.DataFrame(items).to_csv(DEST/f'{name}.csv',index=False)
    write(DEST/'results.json',results)
    write(DEST/'sources.json',{'data_sha256':sha(ROOT/'data/cell30/cell_30_train.csv'),
          'origins':list(OUTER),'sources':provenance,'fitting':False,'gate_training':False,
          'submission':False,'history_previously_exposed':True})
    lines = ['# Cell30：独立专家与融合预测对照', '',
             '结论：本轮独立专家中，没有一个版本同时超过 R30 的 MAE、RMSE。没有使用跨模型融合权重，没有训练门控，没有提交官网。', '',
             '## 口径', '',
             '- 相同训练文件、30 个小区、每次 289 步；主要评估起点为 576、1008、1439，标签区间不重叠。',
             '- 表中是三个区间拼接后的五项指标，不能当作官网隐藏测试分数。所有历史区间此前已被查看；本轮不根据结果挑选并发布“最优模型”。',
             '- early_rebuilt 是早期融合配方的重建版本，部分原始权重已丢失，不能把它当作原官网提交的逐点精确复现。R30 为已冻结的另一融合对照。',
             '- 原有专家复用保存的独立预测；Timestral、t0-gamma 使用固定版本预训练权重重新推理，各完成 3 种输入方式 × 7 个起点。本轮没有重新训练这些预训练模型。',
             '- raw/log 表示原始值/log1p 输入；joint/uni 表示多变量联合/逐小区独立输入；clock 仅使用已知日内正余弦。',
             '- median 为单模型中位数；integral 为单模型分位数积分得到的近似均值，端点平坦外推，不是跨模型融合。',
             '- pure_lstm_s* 是单个种子；pure_lstm_3seeds 是相同架构三个种子的平均，应与单 checkpoint 区分。', '',
             '## 全部指标', '',
             '改善率为 100×(1−候选误差/参照误差)，正数表示更好。最后两列以 R30 为参照。', '',
             '| 模型/配置 | MAE | RMSE | MAPE | Masked≥30万 | Masked≥100万 | MAE改善% | RMSE改善% |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        vals = [row[k] for k in METRICS] + [row['gain_vs_round30_MAE_pct'],row['gain_vs_round30_RMSE_pct']]
        lines.append('| '+row['model']+' | '+' | '.join(f'{v:.4f}' for v in vals)+' |')
    lines += ['', '## 诊断', '',
              '- TimesFM-log 相对 R30：MAE 退步 0.914%，RMSE 改善 0.277%。三个区间的 MAE 均退步，RMSE 在两个区间改善。',
              '- t0-gamma raw_uni 的近似均值相对 R30：RMSE 改善 1.127%，三个区间均改善；MAE 退步 7.865%，三个区间均退步。它不是满足双指标目标的替代方案。',
              '- 该近似均值在真实流量≥100万的历史样本上优于早期重建基准（MAE 4.057%、RMSE 4.549%），但在低于30万和30万至100万区间明显变差。真实流量分段仅用于事后解释，预测时不可据此选择专家。',
              '- 同一个新模型，均值预测比中位数更能照顾大误差，代价是整体上移。这是损失目标之间的取舍，不能据此推断“更大模型一定更准确”。',
              '- Timestral 本轮逐小区输入的中位数优于联合输入；联合处理其他小区并未自动带来收益。下一步应先检查哪些历史可见状态能可靠识别这种差异，而非直接用真实未来流量分段门控。',
              '- 当前没有证据支持去掉融合。后续若恢复门控研究，应保留 R30/早期基准、控制修正幅度，并只用预测起点前已成熟的标签拟合；新增大模型仅作为可拒绝的候选。', '',
              '## 文件与复现', '',
              '- comparison.csv：全部五指标，以及相对早期重建基准、R30 的改善率。',
              '- per_fold.csv：各验证区间分数；flow_bands.csv：按真实流量事后诊断。',
              '- prediction_differences.csv：正式时段预测与 R30 的数值差异、历史残差相关性。数值差异不是预测误差。',
              '- csv/：每个独立配置及融合参照的正式预测，均为 289 行、时间列+30 小区，有限、非负、顺序正确；未提交。',
              '- sources.json / results.json：来源与可检查的全部评估结果。',
              '- 在 portal_routes_20261031 目录运行 `py -3.13 round34_independent.py` 可复现报告；需要已有预测缓存、NumPy、pandas、SciPy。', '',
              '原 plan.json 保留最初注册的门控研究方案；用户随后要求先做独立专家比较，因此门控实验尚未执行。', '']
    (DEST/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    print(pd.DataFrame(rows)[['model','MAE','RMSE','gain_vs_early_MAE_pct','gain_vs_early_RMSE_pct','dual_wins_vs_early']].to_string(index=False))


if __name__ == '__main__':
    main()
