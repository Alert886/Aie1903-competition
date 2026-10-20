"""Normal member without the cell-identity embedding (zeroed and frozen after the usual initialisation).

Backup experiment after the amplitude-anchor gate in ../lstm_amplitude_20261019 stopped. Hypothesis: the 16-d cell
embedding is the memorisation channel that makes the normal member degrade with longer training. R0 retrains the original
configuration through the same code path; G differs only in the embedding. Each replaces the 0.525 normal share inside
bestpure, then the frozen volatility layer is applied without refitting.
"""
from pathlib import Path
import argparse
import dataclasses
import gc
import sys
import time
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
sys.path.insert(0, str(P / 'lstm_accuracy_next'))
sys.path.insert(0, str(P / 'volatility_decision_20261019'))
sys.path.insert(0, str(P / 'volatility_gate_20261019'))
import accuracy as acc
import decision as vd
import gated as vg
from lstm_lab.core import Data, metrics, METRICS, sha, write_json, read_json

DEV = [720, 864, 1008]
CONF = [576, 1152, 1439]
ALL = sorted(DEV + CONF)
FINAL = 1728
H = 289
TOL = 1e-8
SEEDS = [42, 1903, 2026]
STEPS = (100, 250)
RECIPES = ['R0', 'G']
NORMAL_WEIGHT = 0.525
BUDGET_SECONDS = 1200
TRAIN_SHA = '619d3b3cf92341b534169c07151bf4fad8719490bad6b14f665b31f0e651f727'
BESTPURE = 'lstm_refine_20261018/runs/cache_final/head09_alpha0p25/{o}.npy'
NORMAL = 'lstm_accuracy_next/runs/final/member2/equal_average/{o}.npy'
OLD_SEED = 'lstm_accuracy_next/runs/models/normal_peer_season/seed{s}/{o}/prediction0100.npy'
LAYER = dict(structure='cell_block', threshold=3e5, kappa=0.1, cal=0.0045)


def base_config(seed):
    cfg = next(c for c in acc.configurations() if c.name == 'normal_peer_season')
    return dataclasses.replace(cfg, seed=seed)


def build(recipe, cfg):
    model = acc.Model(cfg).cuda()
    if recipe == 'G':
        with torch.no_grad():
            model.embedding.weight.zero_()
        model.embedding.weight.requires_grad_(False)
    return model


def folder(recipe, seed, origin):
    return ROOT / 'runs/models' / recipe / f'seed{seed}' / str(origin)


class Budget:
    def __enter__(self):
        self.path = ROOT / 'runs/budget.json'
        self.state = read_json(self.path) if self.path.exists() else dict(cap_seconds=BUDGET_SECONDS, charged_seconds=0.0, events=[])
        if self.state['charged_seconds'] >= BUDGET_SECONDS:
            raise RuntimeError('GPU budget exhausted')
        self.start = time.perf_counter()
        return self

    def __exit__(self, typ, value, tb):
        seconds = time.perf_counter() - self.start
        self.state['charged_seconds'] += seconds
        self.state['events'].append(dict(seconds=seconds, complete=typ is None, utc_epoch=time.time()))
        write_json(self.path, self.state)


def train(recipe, seed, origin):
    out = folder(recipe, seed, origin)
    if (out / 'complete.json').exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    cfg = base_config(seed)
    acc.runtime(seed)
    data = Data()
    with Budget():
        bank = acc.Bank(data, origin, cfg, 'cuda')
        model = build(recipe, cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=.01)
        history = []
        for step in range(1, max(STEPS) + 1):
            model.train()
            b = bank.batch(torch.randint(len(bank.origins) - 1, (cfg.windows,), device='cuda'))
            opt.zero_grad(set_to_none=True)
            v = acc.loss(model(b), b, cfg, bank.scales)
            if not torch.isfinite(v):
                raise RuntimeError('nonfinite loss')
            v.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if step in STEPS:
                np.save(out / f'prediction{step:04}.npy', acc.infer(model, bank))
                torch.save(dict(recipe=recipe, config=dataclasses.asdict(cfg), state_dict=model.state_dict(), step=step), out / f'step{step:04}.pt')
                history.append(dict(step=step, loss=float(v.detach())))
        if recipe == 'G' and model.embedding.weight.abs().max().item() != 0.0:
            raise RuntimeError('embedding moved away from zero')
        write_json(out / 'complete.json', dict(recipe=recipe, seed=seed, origin=origin, history=history,
                                               source_sha256=sha(ROOT / 'noembed.py'), accuracy_sha256=sha(P / 'lstm_accuracy_next/accuracy.py')))
    del bank, model
    gc.collect()
    torch.cuda.empty_cache()


def register():
    if (ROOT / 'protocol.json').exists():
        raise SystemExit('already registered')
    files = {pat.format(o=o): sha(P / pat.format(o=o)) for pat in [BESTPURE, NORMAL] for o in ALL + [FINAL]}
    write_json(ROOT / 'protocol.json', dict(
        created_unix=time.time(), status='registered_before_training',
        motivation='Backup after ../lstm_amplitude_20261019 gate stopped (shape slope 0.91, member amplitude already above prefix estimate).',
        recipes=dict(R0='normal_peer_season retrained through this code path (matched control)',
                     G='same, cell embedding zeroed after initialisation and frozen; RNG consumption unchanged'),
        seeds=SEEDS, steps=list(STEPS), budget_seconds=BUDGET_SECONDS,
        candidate='layer(bestpure + 0.525 * (mean_seeds(recipe@step) - old normal member)); layer = frozen ' + str(LAYER),
        champion='layer(bestpure)',
        dev_gate='Candidates G@100, G@250. Vs champion: >=4 strict metric wins, positive gain, >=2/3 DEV folds, worst single <=2%. Vs matched R0 at the same step: gain >= 0.25% and >=2/3 folds. Mechanism: DEV gain of G@250 >= G@100 vs champion.',
        freeze='At most one: 5 wins first, then 100 before 250, then DEV gain.',
        acceptance='Six windows vs champion: >=4 metric wins, positive gain, >=4/6 folds, every fold-metric <= 1.02. No change after CONF.',
        training_runs='DEV 18; CONF G and R0 18; FINAL G 3. Hard cap 42.',
        leakage='Bank masks labels at the cutoff; prefix invariance checked by multiplying rows >= cutoff by 99.',
        limitations='Six overlapping, repeatedly exposed windows; exploratory backtest.',
        sources={'noembed.py': sha(ROOT / 'noembed.py'), 'accuracy.py': sha(P / 'lstm_accuracy_next/accuracy.py'),
                 'pure_lstm.py': sha(P / 'lstm_pure_next/pure_lstm.py'), 'train_csv': TRAIN_SHA},
        input_sha256=files))
    print('registered')


def guard():
    p = read_json(ROOT / 'protocol.json')
    for name, path in [('noembed.py', ROOT / 'noembed.py'), ('accuracy.py', P / 'lstm_accuracy_next/accuracy.py'),
                       ('pure_lstm.py', P / 'lstm_pure_next/pure_lstm.py')]:
        if p['sources'][name] != sha(path):
            raise SystemExit(name + ' changed after registration')
    for name, h in p['input_sha256'].items():
        if sha(P / name) != h:
            raise SystemExit('input changed: ' + name)
    data = Data()
    if data.fingerprint['train_sha256'] != TRAIN_SHA:
        raise SystemExit('training data changed')
    return data


def checks():
    data = guard()
    cfg = base_config(42)
    acc.runtime(42)
    a = build('R0', cfg)
    acc.runtime(42)
    g = build('G', cfg)
    same = all(torch.equal(x, y) for (n, x), (_, y) in zip(a.state_dict().items(), g.state_dict().items()) if n != 'embedding.weight')
    changed = Data()
    changed.values[576:] *= 99
    bank, other = acc.Bank(data, 576, cfg, 'cuda'), acc.Bank(changed, 576, cfg, 'cuda')
    invariant = all(np.array_equal(acc.infer(m, bank), acc.infer(m, other)) for m in [a, g])
    write_json(ROOT / 'runs/checks.json', dict(identical_except_embedding=bool(same), prefix_invariant=bool(invariant),
                                               embedding_zero=bool(g.embedding.weight.abs().max().item() == 0.0)))
    if not (same and invariant):
        raise SystemExit('checks failed')
    print('CHECKS_OK')


def mean_prediction(recipe, step, origin):
    return np.mean([np.load(folder(recipe, s, origin) / f'prediction{step:04}.npy') for s in SEEDS], axis=0)


def layer(values, origin, p):
    v = vd.volatility(values[:origin], origin, LAYER['structure'])
    return p * vg.factor(v, p, LAYER['threshold'], LAYER['kappa'], LAYER['cal'])


def assemble(data, recipe, step, origin):
    b = np.load(P / BESTPURE.format(o=origin)).astype(np.float64)
    n = np.load(P / NORMAL.format(o=origin)).astype(np.float64)
    p = layer(data.values, origin, b + NORMAL_WEIGHT * (mean_prediction(recipe, step, origin) - n))
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError('invalid prediction')
    return p


def champion(data, origin):
    return layer(data.values, origin, np.load(P / BESTPURE.format(o=origin)).astype(np.float64))


def summary(rows):
    r = np.array(rows)
    mean = r.mean(0)
    return dict(ratios=r.tolist(), mean_gain_percent=float(100 * (1 - r.mean())),
                metric_gain_percent=dict(zip(METRICS, (100 * (1 - mean)).tolist())),
                metric_wins=int((mean < 1 - TOL).sum()), fold_wins=int((r.mean(1) < 1 - TOL).sum()),
                worst_single_deterioration_percent=float(max(0.0, 100 * (r.max() - 1))))


def compare(data, origins, candidate, reference):
    rows = []
    for o in origins:
        y = data.values[o:o + H]
        a, b = metrics(y, candidate[o]), metrics(y, reference[o])
        rows.append([a[k] / b[k] for k in METRICS])
    return summary(rows)


def dev():
    data = guard()
    if not read_json(ROOT / 'runs/checks.json')['prefix_invariant']:
        raise SystemExit('run checks first')
    for recipe in RECIPES:
        for seed in SEEDS:
            for o in DEV:
                train(recipe, seed, o)
    drift = {o: float(max(abs(np.load(folder('R0', s, o) / 'prediction0100.npy') - np.load(P / OLD_SEED.format(s=s, o=o))).max() for s in SEEDS))
             for o in DEV}
    champ = {o: champion(data, o) for o in DEV}
    rows = []
    for step in STEPS:
        r0 = {o: assemble(data, 'R0', step, o) for o in DEV}
        g = {o: assemble(data, 'G', step, o) for o in DEV}
        rows.append(dict(name=f'G@{step}', step=step, vs_champion=compare(data, DEV, g, champ),
                         vs_matched=compare(data, DEV, g, r0), matched_vs_champion=compare(data, DEV, r0, champ)))
    gains = {r['step']: r['vs_champion']['mean_gain_percent'] for r in rows}
    mechanism = gains[250] >= gains[100] - 1e-9
    for r in rows:
        c, m = r['vs_champion'], r['vs_matched']
        r['eligible'] = bool(c['metric_wins'] >= 4 and c['mean_gain_percent'] > 1e-6 and c['fold_wins'] >= 2
                             and c['worst_single_deterioration_percent'] <= 2 + 1e-6 and m['mean_gain_percent'] >= 0.25
                             and m['fold_wins'] >= 2 and mechanism)
        print(r['name'], 'vs champion', round(c['mean_gain_percent'], 4), c['metric_wins'], c['fold_wins'],
              {k: round(x, 3) for k, x in c['metric_gain_percent'].items()}, '| vs R0', round(m['mean_gain_percent'], 4), m['fold_wins'],
              '| R0 vs champion', round(r['matched_vs_champion']['mean_gain_percent'], 4), 'ELIGIBLE' if r['eligible'] else '')
    eligible = sorted([r for r in rows if r['eligible']],
                      key=lambda r: (r['vs_champion']['metric_wins'] != 5, r['step'], -r['vs_champion']['mean_gain_percent']))
    write_json(ROOT / 'runs/development.json', dict(protocol_sha256=sha(ROOT / 'protocol.json'), rows=rows, mechanism_250_not_worse=bool(mechanism),
                                                     r0_step100_max_abs_vs_old=drift, budget=read_json(ROOT / 'runs/budget.json')))
    write_json(ROOT / 'runs/frozen.json', dict(created_unix=time.time(), development_sha256=sha(ROOT / 'runs/development.json'),
                                                selected=[dict(name=r['name'], step=r['step']) for r in eligible[:1]], CONF_not_read=True))
    print('mechanism', mechanism, 'R0 drift vs old seeds', drift, 'FROZEN', [r['name'] for r in eligible[:1]])


def confirm():
    data = guard()
    frozen = read_json(ROOT / 'runs/frozen.json')
    if frozen['development_sha256'] != sha(ROOT / 'runs/development.json') or not frozen['selected']:
        raise SystemExit('nothing frozen')
    if (ROOT / 'runs/confirmation.json').exists():
        raise SystemExit('already confirmed')
    step = frozen['selected'][0]['step']
    for recipe in RECIPES:
        for seed in SEEDS:
            for o in CONF:
                train(recipe, seed, o)
    for seed in SEEDS:
        train('G', seed, FINAL)
    champ = {o: champion(data, o) for o in ALL}
    g = {o: assemble(data, 'G', step, o) for o in ALL + [FINAL]}
    r0 = {o: assemble(data, 'R0', step, o) for o in ALL}
    six = compare(data, ALL, g, champ)
    accepted = bool(six['metric_wins'] >= 4 and six['mean_gain_percent'] > 1e-6 and six['fold_wins'] >= 4
                    and six['worst_single_deterioration_percent'] <= 2 + 1e-6)
    out = ROOT / 'runs/final' / frozen['selected'][0]['name'].replace('@', '_step')
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for o, p in g.items():
        np.save(out / f'{o}.npy', p)
        files[str(o)] = sha(out / f'{o}.npy')
    sys.path.insert(0, str(P / 'foundation_gate_20261018'))
    from predict_frozen import write_official
    csv = out / 'candidate_official.csv'
    write_official(csv, g[FINAL], data.timestamps[FINAL:].strftime('%Y-%m-%d %H:%M:%S').tolist(), data.columns)
    write_json(ROOT / 'runs/confirmation.json', dict(frozen_sha256=sha(ROOT / 'runs/frozen.json'), step=step, six_windows=six,
                                                      matched_six_windows=compare(data, ALL, g, r0), accepted=accepted,
                                                      predictions=files, csv=dict(path=csv.relative_to(P).as_posix(), sha256=sha(csv)),
                                                      budget=read_json(ROOT / 'runs/budget.json')))
    print('six windows vs champion', round(six['mean_gain_percent'], 4), six['metric_wins'], six['fold_wins'],
          round(six['worst_single_deterioration_percent'], 3), {k: round(x, 3) for k, x in six['metric_gain_percent'].items()},
          'ACCEPT' if accepted else 'reject')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['register', 'checks', 'dev', 'confirm'])
    globals()[ap.parse_args().mode]()
