"""Round 62: Sunday-Purged Weekday-Only Context & Truncated Window Study on RTX 5090."""
import argparse
import numpy as np
import pandas as pd
from round33_protocol import ROOT, METRICS, metrics, read, write, sha
from round48_plan import ORIGINS, OUTER, H, mature, OUT as R48
from round41_fit import at_quantile, integral

OUT = ROOT.parent / 'round62_cell30_sunday_purged_context_20261104'
G62 = OUT / 'gpu'
R60 = ROOT.parent / 'round60_cell30_gpu_representations_20261104'
CANDIDATES = ('wk_purged_blend_15', 'wk_576_blend_15', 'wk_purged_pure')


def register():
    assert not (OUT / 'plan.json').exists(), 'Plan already registered.'
    r48 = read(R48 / 'plan.json')
    r60 = read(R60 / 'frozen.json')
    write(OUT / 'plan.json', dict(
        study='R62 Sunday-purged weekday-only context & truncated window study on RTX 5090',
        hypothesis=(
            'Test whether purging Sunday rows (<290) or restricting foundation context to the most recent '
            '576 weekday steps improves foundation forecast accuracy relative to full-prefix context. '
            'Because causal selection requires >=4 improved metrics on completed past blocks (origin 625) '
            'before replacing the R60 gpu_gated_pareto anchor, if shorter context degrades foundation '
            'attention calibration, causal_select will automatically reject it and preserve R60.'
        ),
        reference='R48 R45_style_causal_rebuild (frozen)',
        origins=list(ORIGINS),
        outer=list(OUTER),
        horizon=H,
        reference_hashes={str(o): sha(R48 / f'predictions/{o}/R45_style_causal_rebuild.npy') for o in ORIGINS},
        r60_gpu_hashes={str(o): r60['prediction_hashes'][f'{o}/gpu_gated_pareto'] for o in ORIGINS},
        prefix_hashes={str(item['origin']): item['sha256'] for item in r48['origins']},
        modes=['wk_full', 'wk_576', 'asinh_wk_full'],
        candidates=list(CANDIDATES),
        primary='causal_selected',
        fallback='R60 gpu_gated_pareto',
        selection_rule=(
            'Before any completed non-cold past origin (origins <= 861), use fallback R60 gpu_gated_pareto. '
            'Once mature non-cold past origins exist (origins 1150, 1439), evaluate candidates on completed '
            'disjoint past blocks ending strictly before origin; pick lowest 0.5*(MAE_ratio + RMSE_ratio) '
            'among candidates with >=4 improved metrics vs R60 gpu_gated_pareto; otherwise keep fallback.'
        ),
        target_mae_ratio=0.985,
        target_rmse_ratio=0.985,
        max_other_metric_ratio=1.008,
        no_current_or_future_labels=True,
        no_outer_hyperparameter_tuning=True,
        all_history_previously_exposed=True,
        chronological_weekday_validation=True,
        weekend_generalization_proven=False,
        official_scores_used_for_fit=False,
        automatic_submission=False,
    ))
    print('REGISTERED', OUT)


def load_wk_variant(family, mode, origin, expected_sha):
    folder = G62 / f'foundation/{family}/{mode}/{origin}'
    meta = read(folder / 'complete.json')
    assert meta['max_observation'] == origin - 1 and meta['input_sha256'] == expected_sha
    q = np.load(folder / 'quantiles.npy')
    levels = np.asarray(meta['levels'], float)
    assert q.shape == (len(levels), H, 30) and np.isfinite(q).all() and (q >= 0).all()
    return q, levels


def build_candidates_for_origin(origin, expected_sha, p60):
    tf_wf_q, tf_wf_l = load_wk_variant('timesfm', 'wk_full', origin, expected_sha)
    tf_w5_q, tf_w5_l = load_wk_variant('timesfm', 'wk_576', origin, expected_sha)
    tf_aw_q, tf_aw_l = load_wk_variant('timesfm', 'asinh_wk_full', origin, expected_sha)

    p_wf = 0.50 * at_quantile(tf_wf_q, tf_wf_l, 0.50) + 0.50 * at_quantile(tf_aw_q, tf_aw_l, 0.50)
    p_w5 = at_quantile(tf_w5_q, tf_w5_l, 0.50)

    out = {
        'wk_purged_blend_15': 0.85 * p60 + 0.15 * p_wf,
        'wk_576_blend_15': 0.85 * p60 + 0.15 * p_w5,
        'wk_purged_pure': p_wf,
    }
    for k, v in out.items():
        assert v.shape == (H, 30) and np.isfinite(v).all() and (v >= 0).all(), k
    return out


def causal_select(origin, y_prefix, preds, fallback):
    prior = [s for s in mature(origin) if mature(s)]
    if not prior:
        return 'fallback_r60', dict(reason='fixed_cold_start_fallback', origins=[])
    truth = np.concatenate([y_prefix[s:s + H] for s in prior])
    f_score = metrics(truth, np.concatenate([fallback[s] for s in prior]))
    rows = []
    for name in CANDIDATES:
        v = metrics(truth, np.concatenate([preds[name][s] for s in prior]))
        ratios = v / f_score
        qualifies = bool((v < f_score).sum() >= 4 and max(ratios) <= 1.005)
        rows.append(dict(
            candidate=name,
            mae_rmse_ratio=float(0.5 * (ratios[0] + ratios[1])),
            mean_ratio=float(ratios.mean()),
            improved_vs_r60=int((v < f_score).sum()),
            qualifies=qualifies,
            ratios=ratios.tolist(),
        ))
    eligible = [r for r in rows if r['qualifies']]
    chosen = min(eligible, key=lambda r: (r['mae_rmse_ratio'], CANDIDATES.index(r['candidate'])))['candidate'] if eligible else 'fallback_r60'
    return chosen, dict(origins=prior, last_label=max(prior) + H - 1, candidates=rows)


def fit():
    assert not (OUT / 'frozen.json').exists(), 'Already frozen.'
    plan = read(OUT / 'plan.json')
    assert read(G62 / 'complete.json')['complete']
    preds = {k: {} for k in (*CANDIDATES, 'causal_selected')}
    fallback = {}
    records = []
    hashes = {}
    for o in ORIGINS:
        prefix_path = R48 / f'prefix_{o}.csv'
        assert sha(prefix_path) == plan['prefix_hashes'][str(o)]
        y_prefix = pd.read_csv(prefix_path).iloc[:, 1:].to_numpy(float)

        p60_path = R60 / f'predictions/{o}/gpu_gated_pareto.npy'
        assert sha(p60_path) == plan['r60_gpu_hashes'][str(o)]
        p60 = np.load(p60_path)
        fallback[o] = p60

        cand_map = build_candidates_for_origin(o, plan['prefix_hashes'][str(o)], p60)
        for name, val in cand_map.items():
            preds[name][o] = val

        chosen, sel_info = causal_select(o, y_prefix, preds, fallback)
        preds['causal_selected'][o] = (p60 if chosen == 'fallback_r60' else preds[chosen][o]).copy()

        folder = OUT / f'predictions/{o}'
        folder.mkdir(parents=True, exist_ok=True)
        for name in preds:
            p = preds[name][o]
            np.save(folder / f'{name}.npy', p)
            hashes[f'{o}/{name}'] = sha(folder / f'{name}.npy')

        rec = dict(origin=o, last_observed_index=o - 1, chosen=chosen, selection=sel_info)
        write(folder / 'fit.json', rec)
        records.append(rec)
        print('FROZEN', o, chosen, flush=True)

    write(OUT / 'frozen.json', dict(
        records=records,
        prediction_hashes=hashes,
        primary=plan['primary'],
        outer_scores_read=False,
        automatic_submission=False,
    ))


def score():
    assert not (OUT / 'evaluation.json').exists(), 'Already evaluated.'
    plan = read(OUT / 'plan.json')
    frozen = read(OUT / 'frozen.json')
    frame = pd.read_csv(ROOT / 'data/cell30/cell_30_train.csv')
    y = frame.iloc[:, 1:].to_numpy(float)
    truth = np.concatenate([y[o:o + H] for o in OUTER])
    ref = {o: np.load(R48 / f'predictions/{o}/R45_style_causal_rebuild.npy') for o in OUTER}
    baseline = metrics(truth, np.concatenate([ref[o] for o in OUTER]))

    names = ['R45_style_causal_rebuild', *CANDIDATES, 'causal_selected']
    rows = []
    blocks = []
    comparisons = []
    for name in names:
        ps = {}
        for o in OUTER:
            if name == 'R45_style_causal_rebuild':
                ps[o] = ref[o]
            else:
                path = OUT / f'predictions/{o}/{name}.npy'
                assert sha(path) == frozen['prediction_hashes'][f'{o}/{name}']
                ps[o] = np.load(path)
        pred = np.concatenate([ps[o] for o in OUTER])
        s = metrics(truth, pred)
        rows.append(dict(model=name, **dict(zip(METRICS, s))))
        counts = []
        for o in OUTER:
            sv = metrics(y[o:o + H], ps[o])
            bv = metrics(y[o:o + H], ref[o])
            counts.append(int((sv < bv).sum()))
            blocks.append(dict(model=name, origin=o, **dict(zip(METRICS, sv))))
        ratios = s / baseline
        comparisons.append(dict(
            model=name,
            mae_reduction_pct=float(100.0 * (1.0 - ratios[0])),
            rmse_reduction_pct=float(100.0 * (1.0 - ratios[1])),
            mean_ratio=float(ratios.mean()),
            mean_error_reduction_pct=float(100.0 * (1.0 - ratios.mean())),
            improved_metrics=int((s < baseline).sum()),
            improved_metrics_by_fold=counts,
            max_other_metric_ratio=float(max(ratios[2:])),
            metric_ratios=dict(zip(METRICS, ratios.tolist())),
            absolute_deltas=dict(zip(METRICS, (s - baseline).tolist())),
        ))

    pd.DataFrame(rows).to_csv(OUT / 'pooled_metrics.csv', index=False)
    pd.DataFrame(blocks).to_csv(OUT / 'fold_metrics.csv', index=False)
    write(OUT / 'evaluation.json', dict(
        pooled=rows,
        folds=blocks,
        comparisons=comparisons,
        primary=comparisons[-1],
        recipe_fixed_before_outer_scoring=True,
        chronological=True,
        reference_is_rebuilt_method_not_official_weights=True,
        all_history_previously_exposed=True,
        weekend_generalization_proven=False,
        automatic_submission=False,
    ))
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(comparisons).drop(columns=['metric_ratios', 'absolute_deltas']).to_string(index=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['plan', 'fit', 'score'])
    a = p.parse_args()
    {'plan': register, 'fit': fit, 'score': score}[a.stage]()
