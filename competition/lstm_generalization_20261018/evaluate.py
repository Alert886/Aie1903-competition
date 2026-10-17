"""Immutable registration and DEV-only selection, separate from pure training."""
import argparse, json, time
import numpy as np
import subspace as s

r = s.r
KEYS = ['MAE', 'RMSE', 'MAPE', 'M3', 'M6']
BASE = 'lstm_accuracy_next/runs/final/ensemble/equal_average'


def vec(y, p):
    # Use the original competition scorer, not the differentiable training surrogate.
    from pure_lstm import metrics
    scores = metrics(y, p)
    return np.array([scores[k] for k in KEYS])


def describe(ratios):
    mean = ratios.mean(0)
    return {'mean_ratio': float(ratios.mean()), 'mean_gain_percent': float((1-ratios.mean())*100),
        'mean_metric_gain_percent': dict(zip(KEYS, ((1-mean)*100).tolist())),
        'improved_metrics': int((mean < 1).sum()),
        'winning_windows': int((ratios.mean(1) < 1).sum()),
        'worst_metric_regression_percent': float((ratios.max()-1)*100), 'ratios': ratios.tolist()}


def register():
    path = s.ROOT/'protocol.json'
    assert not path.exists(), 'Use a new experiment for changed registration'
    weight_hashes = {}
    for start in s.STARTS:
        for seed in s.SEEDS:
            for origin in s.ALL:
                p = s.checkpoint(start, seed, origin)
                weight_hashes[str(p.relative_to(s.PROJECT)).replace('\\', '/')] = r.sha(p)
    dev_baseline_hashes = {f'{BASE}/{o}.npy': r.sha(s.PROJECT/BASE/f'{o}.npy') for o in s.DEV}
    for start in s.STARTS:
        for origin in s.DEV:
            p = s.checkpoint(start, 42, origin).parent/'prediction0100.npy'
            dev_baseline_hashes[str(p.relative_to(s.PROJECT)).replace('\\', '/')] = r.sha(p)
    protocol = {'created_epoch': time.time(),
        'mechanism': 'Restrict trainable subspace while continuing own same-prefix forecast-step100 weights',
        'hypothesis': 'Frozen early representations may resist train-loss reduction accompanied by worsening DEV low/mid-flow bias. Observed feature drift is not proof of causality.',
        'not_repeated': ['No new loss/quantile sweep', 'No larger network', 'No dropout/weight-decay sweep',
                         'No seasonal decomposition redesign', 'No ridge/retrieval', 'No new pretraining recipe'],
        'sources': [{'paper': 'https://arxiv.org/abs/2202.10054',
                     'official_code': 'https://github.com/AnanyaKumar/transfer_learning',
                     'use': 'Feature-distortion hypothesis only; vision results are not claimed to transfer. No downloaded code/weights/data.'}],
        'development': s.DEV, 'confirmation': s.CONF, 'all_origins': s.ALL,
        'selection_seed': 42, 'final_seeds': s.SEEDS,
        'starting_recipes': s.STARTS, 'starting_forecast_step': 100,
        'starting_weights_sha256': weight_hashes,
        'initialization': 'Own frozen original-data-only weights, previously initialized randomly. Same origin and seed only; this phase is continuation, not new random initialization or external pretraining.',
        'modes': {'full': 'All forecast-used parameters (exclude unused reconstruction_head)',
                  'head': 'Only head.0 and head.3 (two-layer forecast MLP)',
                  'linear': 'Only head.3 final linear layer'},
        'configurations': 6, 'additional_update_checkpoints': s.CHECKPOINTS,
        'forecast_total_checkpoints': [100+x for x in s.CHECKPOINTS],
        'selection_candidates': 18,
        'optimizer': 'Fresh AdamW in ALL modes, lr1e-4 wd.01; original optimizer state was not saved. Full-reset is the matched control; it is not assumed equal to the previous uninterrupted600-step result.',
        'unchanged': 'Original point/normal loss, 4windows x217cells, FP32, dropout.1, width128, patch12, multiscale and causal peers; no new target, augmentation, sampling or decoder modification.',
        'gradient_clipping': 'Norm1 over the selected trainable parameters; changed clipping scale induced by a smaller subspace is part of this intervention and logged.',
        'randomness': 'CPU batch schedule generator seed=seed*100000+origin shared across modes; forward RNG reset every step to seed*10000000+origin*1000+extra_step, isolating dropout stream from backward effects.',
        'module_mode': 'All modules stay train() on update steps even when frozen, keeping dropout behavior; eval() only for prediction. No batch-normalization running statistics exist.',
        'causal_boundary': 'Training Bank copies raw[:origin]; target mask excludes all labels>=origin. Future calendar only is known. Level, spread, peers, smoothing and seasonal base use visible history; raw seasonal horizon289 reuses horizon1 phase and never consumes origin.',
        'external_exclusion': 'No foundation-model weights, predictions, teacher labels, distillation or external data. Pure9 prediction caches are evaluator-only.',
        'reference': BASE, 'dev_baseline_hashes': dev_baseline_hashes,
        'selection': 'Only candidates with pure9 mean_ratio<1, >=4 improved mean metrics, >=2/3 winning DEV windows and every fold-metric ratio<=1.02 qualify. Prefer5 improved metrics, then lower mean_ratio, lower worst regression, fewer trainable parameters, fewer extra updates, lexical ID. Freeze at most2 distinct predictions. Empty freeze ends the experiment without CONF/ALL7.',
        'matched_control': 'Report every candidate relative to full-reset continuation with the SAME start/origin/seed/additional-update checkpoint, plus unchanged step100. A gain versus a weak control alone does not qualify.',
        'conditional_final': 'Only frozen eligible candidates and their matched full controls run seeds42/1903/2026 ALL7, using their own same-prefix step100 weights. Report each seed and equal average without reselection; no new blend search. Confirm once after freeze.',
        'all_historical_exposed': True,
        'limitations': 'Overlapping historically exposed windows are not independent or blind. Early checkpoint families were chosen using prior DEV evidence. Single-model vs pure9 nine-network reference is intentionally stringent. Fixed-weight reload is distinct from bitwise retraining.',
        'gpu_stage_cap_seconds': 3600, 'gpu_start_status': 'Await parent allocation; registration and CPU checks only first',
        'data_fingerprint': r.Data().fingerprint,
        'diagnosis_hashes': {n: r.sha(s.ROOT/n) for n in ['diagnose.py', 'runs/diagnosis.json', 'runs/diagnosis_summary.json']}}
    r.write_json(path, protocol)
    r.write_json(s.ROOT/'runs/registration.json', {'sources': s.stamp(), 'created_epoch': time.time()})
    print(json.dumps({'configurations': 6, 'checkpoints': s.CHECKPOINTS, 'starting_checkpoints': len(weight_hashes), 'protocol_sha256': r.sha(path)}))


def select():
    protocol = s.validate()
    assert not (s.ROOT/'runs/frozen.json').exists()
    for path, digest in protocol['dev_baseline_hashes'].items():
        assert r.sha(s.PROJECT/path) == digest
    data = r.Data()
    ys = [data.values[o:o+289] for o in s.DEV]
    baseline = np.stack([vec(y, np.load(s.PROJECT/BASE/f'{o}.npy')) for y, o in zip(ys, s.DEV)])
    rows, predictions = [], {}
    for start in s.STARTS:
        startscores = np.stack([vec(y, np.load(s.checkpoint(start, 42, o).parent/'prediction0100.npy')) for y, o in zip(ys, s.DEV)])
        for mode in s.MODES:
            for step in s.CHECKPOINTS:
                values, controls, hashes = [], [], {}
                for y, origin in zip(ys, s.DEV):
                    d = s.folder(start, mode, 42, origin)
                    meta = r.read_json(d/'complete.json')
                    assert meta['identity']['sources'] == s.stamp() and meta['identity']['origin'] == origin
                    p = d/f'prediction{step:04}.npy'
                    a = np.load(p)
                    assert a.shape == (289, 217) and np.isfinite(a).all() and (a >= 0).all()
                    values.append(a)
                    controls.append(vec(y, np.load(s.folder(start, 'full', 42, origin)/f'prediction{step:04}.npy')))
                    for q in [p, d/f'step{step:04}.pt', d/'complete.json']:
                        hashes[str(q.relative_to(s.ROOT)).replace('\\', '/')] = r.sha(q)
                scores = np.stack([vec(y, a) for y, a in zip(ys, values)])
                identifier = f'{start}_{mode}_extra{step}'
                rows.append({'id': identifier, 'start': start, 'mode': mode, 'extra_step': step,
                    'trainable_parameters': meta['trainable_parameters'], 'input_hashes': hashes,
                    'vs_pure9': describe(scores/baseline), 'vs_full_reset': describe(scores/np.stack(controls)),
                    'vs_unchanged100': describe(scores/startscores)})
                predictions[identifier] = np.stack(values)
    def eligible(row):
        m = row['vs_pure9']
        return m['mean_ratio'] < 1 and m['improved_metrics'] >= 4 and m['winning_windows'] >= 2 and m['worst_metric_regression_percent'] <= 2+1e-7
    ranking = sorted([row for row in rows if eligible(row)], key=lambda row: (
        row['vs_pure9']['improved_metrics'] != 5, row['vs_pure9']['mean_ratio'],
        row['vs_pure9']['worst_metric_regression_percent'], row['trainable_parameters'], row['extra_step'], row['id']))
    chosen = []
    for row in ranking:
        if all(not np.allclose(predictions[row['id']], predictions[c['id']], rtol=0, atol=1e-6) for c in chosen):
            chosen.append(row)
        if len(chosen) == 2:
            break
    r.write_json(s.ROOT/'runs/all_dev_results.json', rows)
    for candidate in chosen:
        for origin, a in zip(s.DEV, predictions[candidate['id']]):
            p = s.ROOT/f'runs/final/{candidate["id"]}/42/{origin}.npy'
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, a)
    r.write_json(s.ROOT/'runs/frozen.json', {'sources': s.stamp(), 'development_only': True,
        'created_epoch': time.time(), 'ranking': [x['id'] for x in ranking], 'candidates': chosen,
        'empty_means_no_confirmation': True})
    print(json.dumps({'eligible': len(ranking), 'frozen': [x['id'] for x in chosen]}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['register', 'select'])
    args = parser.parse_args()
    globals()[args.command]()
