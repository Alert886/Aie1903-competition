"""Cross-scale and decoder residuals for the normal LSTM member, with a matched retrain of the original recipe."""
from pathlib import Path
import argparse
import dataclasses
import gc
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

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
H = 289
TOL = 1e-8
SEEDS = [42, 1903, 2026]
STEP = 100
RECIPES = ['R0', 'S', 'D']
NORMAL_WEIGHT = 0.525
BUDGET_SECONDS = 1200
TRAIN_SHA = '619d3b3cf92341b534169c07151bf4fad8719490bad6b14f665b31f0e651f727'
BESTPURE = 'lstm_refine_20261018/runs/cache_final/head09_alpha0p25/{o}.npy'
NORMAL = 'lstm_accuracy_next/runs/final/member2/equal_average/{o}.npy'
LAYER = dict(structure='cell_block', threshold=3e5, kappa=0.1, cal=0.0045)


def preserve_rng(build):
    state = torch.random.get_rng_state()
    cuda = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    module = build()
    torch.random.set_rng_state(state)
    if cuda is not None:
        torch.cuda.set_rng_state(cuda)
    return module


class ScaleSkip(acc.Model):
    """Add the finer-scale representation into each coarser scale, gated by a coefficient that starts at zero."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.scale_gate = nn.Parameter(torch.zeros(2))

    def forward(self, b):
        out, sequences = encode(self, b)
        memory = torch.cat(sequences, 1)
        return decode(self, b, out, memory, None)


class DecoderSkip(acc.Model):
    """Add a zero-initialised linear map of the encoder summary to every decoder query."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.skip = preserve_rng(lambda: nn.Linear(cfg.width, cfg.width))
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)

    def forward(self, b):
        out, sequences = encode(self, b)
        memory = torch.cat(sequences, 1)
        summary = sequences[0].mean(1)
        return decode(self, b, out, memory, self.skip(summary))


def encode(model, b):
    cfg = model.cfg
    x = b['x']
    n, c, length = x.shape
    wm = x.mean(-1, keepdim=True)
    ws = x.std(-1, keepdim=True, unbiased=False).clamp_min(.1)
    z = (x - wm) / ws
    basez = (b['base'] - b['mu'][None, :, None]) / b['sd'][None, :, None]
    correlation = z @ z.transpose(1, 2) / length
    correlation = correlation.masked_fill(torch.eye(c, device=x.device, dtype=torch.bool)[None], -1e4)
    values, index = correlation.topk(8, dim=-1)
    adjacency = torch.zeros_like(correlation).scatter(-1, index, (5 * values).softmax(-1))
    peer = adjacency @ z
    peerbase = adjacency @ basez
    pooled = []
    flat = z.reshape(n * c, 1, length)
    for k in [13, 73]:
        pooled.append(F.avg_pool1d(F.pad(flat, (k // 2, k // 2), mode='replicate'), k, stride=1).reshape(n, c, length))
    shared = torch.cat([b['clock'], b['global']], -1)[:, None].expand(-1, c, -1, -1)
    features = torch.cat([z[..., None], shared, pooled[0][..., None], pooled[1][..., None], peer[..., None], (z - peer)[..., None]], -1)
    tokens = model.projection(features.reshape(n * c, length // cfg.patch, cfg.patch * 9))
    sequences = []
    previous = None
    gate_index = 0
    for scale in [1, 3, 6]:
        t = tokens if scale == 1 else F.avg_pool1d(tokens.transpose(1, 2), scale).transpose(1, 2)
        h = model.encnorm(t + model.lstm(t)[0])
        h = h + model.ff(h)
        if previous is not None and hasattr(model, 'scale_gate'):
            coarse = F.adaptive_avg_pool1d(previous.transpose(1, 2), h.shape[1]).transpose(1, 2)
            h = h + model.scale_gate[gate_index] * coarse
            gate_index += 1
        previous = h
        sequences.append(h)
    return dict(n=n, c=c, wm=wm, ws=ws, basez=basez, peerbase=peerbase), sequences


def decode(model, b, state, memory, summary):
    cfg = model.cfg
    n, c, wm, ws = state['n'], state['c'], state['wm'], state['ws']
    d = cfg.width
    context = model.context(torch.cat([model.embedding.weight[None].expand(n, -1, -1), wm, ws], -1)).reshape(n * c, 1, d)
    step = torch.arange(0, 289, 4, device=memory.device)
    phase = b['future'][:, None].expand(-1, c, -1, -1)[:, :, step]
    pos = (step.float() / 288)[None, None, :, None].expand(n, c, -1, 1)
    ownbase = ((state['basez'] - wm) / ws)[:, :, step, None]
    otherbase = state['peerbase'][:, :, step, None]
    level = wm[:, :, None, :].expand(-1, -1, len(step), -1)
    spread = ws[:, :, None, :].expand(-1, -1, len(step), -1)
    query = model.future(torch.cat([phase, pos, ownbase, otherbase, level, spread], -1)).reshape(n * c, len(step), d) + context
    if summary is not None:
        query = query + summary[:, None, :]
    decoded = model.attention(query, memory, memory, need_weights=False)[0]
    raw = model.head(model.norm(query + decoded)).transpose(1, 2)
    raw = F.interpolate(raw, size=289, mode='linear', align_corners=True).transpose(1, 2).reshape(n, c, 289, -1)
    factor = ws * b['sd'][None, :, None]
    center = cfg.prior * b['base'] + (1 - cfg.prior) * (wm * b['sd'][None, :, None] + b['mu'][None, :, None])
    loc = center + raw[..., 0] * factor
    sigma = (.1 + F.softplus(raw[..., 1])).clamp_max(2.) * factor
    sigma = sigma.clamp(.03, 1.5)
    beta = -.5 + .75 * torch.sigmoid((loc - np.log(3e5)) / .8)
    return {'point': loc + beta * sigma.square(), 'location': loc, 'sigma': sigma}


def base_config(seed):
    cfg = next(c for c in acc.configurations() if c.name == 'normal_peer_season')
    return dataclasses.replace(cfg, seed=seed)


def build(recipe, cfg):
    if recipe == 'R0':
        return acc.Model(cfg).cuda()
    if recipe == 'S':
        return ScaleSkip(cfg).cuda()
    return DecoderSkip(cfg).cuda()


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
        for step in range(1, STEP + 1):
            model.train()
            batch = bank.batch(torch.randint(len(bank.origins) - 1, (cfg.windows,), device='cuda'))
            opt.zero_grad(set_to_none=True)
            value = acc.loss(model(batch), batch, cfg, bank.scales)
            if not torch.isfinite(value):
                raise RuntimeError('nonfinite loss')
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if step == STEP:
                np.save(out / f'prediction{step:04}.npy', acc.infer(model, bank))
                torch.save(dict(recipe=recipe, state_dict=model.state_dict(), step=step), out / f'step{step:04}.pt')
                history.append(dict(step=step, loss=float(value.detach())))
        write_json(out / 'complete.json', dict(recipe=recipe, seed=seed, origin=origin, history=history,
                                               source_sha256=sha(ROOT / 'skip.py')))
    del bank, model
    gc.collect()
    torch.cuda.empty_cache()


def register():
    if (ROOT / 'protocol.json').exists():
        raise SystemExit('already registered')
    files = {pattern.format(o=o): sha(P / pattern.format(o=o)) for pattern in [BESTPURE, NORMAL] for o in DEV}
    write_json(ROOT / 'protocol.json', dict(
        created_unix=time.time(), status='registered_before_training',
        motivation='The existing normal member already has residuals around the LSTM, feed-forward block and attention. This round adds the two intermediate skips that are absent: a zero-gated residual from each finer scale into the next coarser scale, and a zero-initialised residual from the fine-scale summary into the decoder query.',
        recipes=dict(R0='original normal_peer_season retrained in this script',
                     S='cross-scale residual, two coefficients initialised at zero',
                     D='decoder residual, linear map initialised at zero; its initialisation does not consume the training random stream'),
        seeds=SEEDS, step=STEP, budget_seconds=BUDGET_SECONDS,
        candidate='Frozen volatility layer applied to bestpure + 0.525*(three-seed mean - old normal member). The layer is not refit.',
        champion='The same frozen layer applied to bestpure.',
        dev_gate='Against the champion: at least four strict metric wins, positive mean gain, at least two of three DEV windows, no single deterioration above 2%. Against matched R0: mean gain at least 0.25% and at least two windows. At most one frozen, five wins first, then DEV gain. No confirmation read unless one passes.',
        leakage='Bank masks labels at the cutoff. Prefix invariance is checked by multiplying rows at and after 576 by 99.',
        limitations='DEV windows overlap and have been used before. This is an exploratory backtest.',
        sources={'skip.py': sha(ROOT / 'skip.py'), 'accuracy.py': sha(P / 'lstm_accuracy_next/accuracy.py'), 'train_csv': TRAIN_SHA},
        input_sha256=files))
    print('registered')


def guard():
    p = read_json(ROOT / 'protocol.json')
    if p['sources']['skip.py'] != sha(ROOT / 'skip.py') or p['sources']['accuracy.py'] != sha(P / 'lstm_accuracy_next/accuracy.py'):
        raise SystemExit('source changed after registration')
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
    base = build('R0', cfg)
    acc.runtime(42)
    scale = build('S', cfg)
    acc.runtime(42)
    decoder = build('D', cfg)
    bank = acc.Bank(data, 576, cfg, 'cuda')
    changed = Data()
    changed.values[576:] *= 99
    other = acc.Bank(changed, 576, cfg, 'cuda')
    base.eval()
    scale.eval()
    decoder.eval()
    same = {}
    for name, model in [('S', scale), ('D', decoder)]:
        with torch.inference_mode():
            batch = bank.batch(predict=True)
            same[name] = bool(torch.equal(base(batch)['point'], model(batch)['point']))
    invariant = all(np.array_equal(acc.infer(model, bank), acc.infer(model, other)) for model in [base, scale, decoder])
    write_json(ROOT / 'runs/checks.json', dict(initial_equal=same, prefix_invariant=bool(invariant),
                                               scale_gate_zero=bool(scale.scale_gate.abs().max().item() == 0.0),
                                               decoder_zero=bool(decoder.skip.weight.abs().max().item() == 0.0)))
    if not (all(same.values()) and invariant):
        raise SystemExit('checks failed')
    print('CHECKS_OK', same)


def mean_prediction(recipe, origin):
    return np.mean([np.load(folder(recipe, s, origin) / 'prediction0100.npy') for s in SEEDS], axis=0)


def layer(values, origin, forecast):
    volatility = vd.volatility(values[:origin], origin, LAYER['structure'])
    return forecast * vg.factor(volatility, forecast, LAYER['threshold'], LAYER['kappa'], LAYER['cal'])


def assemble(data, recipe, origin):
    base = np.load(P / BESTPURE.format(o=origin)).astype(np.float64)
    old = np.load(P / NORMAL.format(o=origin)).astype(np.float64)
    forecast = layer(data.values, origin, base + NORMAL_WEIGHT * (mean_prediction(recipe, origin) - old))
    if not np.isfinite(forecast).all() or (forecast < 0).any():
        raise ValueError('invalid prediction')
    return forecast


def champion(data, origin):
    return layer(data.values, origin, np.load(P / BESTPURE.format(o=origin)).astype(np.float64))


def summarize(rows):
    ratios = np.array(rows)
    mean = ratios.mean(0)
    return dict(ratios=ratios.tolist(), mean_gain_percent=float(100 * (1 - ratios.mean())),
                metric_gain_percent=dict(zip(METRICS, (100 * (1 - mean)).tolist())),
                metric_wins=int((mean < 1 - TOL).sum()), fold_wins=int((ratios.mean(1) < 1 - TOL).sum()),
                worst_single_deterioration_percent=float(max(0.0, 100 * (ratios.max() - 1))))


def compare(data, candidate, reference):
    rows = []
    for origin in DEV:
        y = data.values[origin:origin + H]
        a, b = metrics(y, candidate[origin]), metrics(y, reference[origin])
        rows.append([a[k] / b[k] for k in METRICS])
    return summarize(rows)


def dev():
    data = guard()
    if not read_json(ROOT / 'runs/checks.json')['prefix_invariant']:
        raise SystemExit('run checks first')
    for recipe in RECIPES:
        for seed in SEEDS:
            for origin in DEV:
                train(recipe, seed, origin)
    champ = {o: champion(data, o) for o in DEV}
    control = {o: assemble(data, 'R0', o) for o in DEV}
    rows = []
    for recipe in ['S', 'D']:
        candidate = {o: assemble(data, recipe, o) for o in DEV}
        vs_champion = compare(data, candidate, champ)
        vs_control = compare(data, candidate, control)
        eligible = (vs_champion['metric_wins'] >= 4 and vs_champion['mean_gain_percent'] > 1e-6 and vs_champion['fold_wins'] >= 2
                    and vs_champion['worst_single_deterioration_percent'] <= 2 + 1e-6
                    and vs_control['mean_gain_percent'] >= 0.25 and vs_control['fold_wins'] >= 2)
        rows.append(dict(name=recipe, vs_champion=vs_champion, vs_matched=vs_control, eligible=bool(eligible)))
        c, m = vs_champion, vs_control
        print(recipe, 'vs champion', round(c['mean_gain_percent'], 4), c['metric_wins'], c['fold_wins'],
              {k: round(v, 3) for k, v in c['metric_gain_percent'].items()},
              '| vs R0', round(m['mean_gain_percent'], 4), m['fold_wins'], 'ELIGIBLE' if eligible else '')
    print('R0 vs champion', round(compare(data, control, champ)['mean_gain_percent'], 4))
    eligible = sorted([r for r in rows if r['eligible']], key=lambda r: (r['vs_champion']['metric_wins'] != 5, -r['vs_champion']['mean_gain_percent'], r['name']))
    write_json(ROOT / 'runs/development.json', dict(protocol_sha256=sha(ROOT / 'protocol.json'), rows=rows,
                                                     r0_vs_champion=compare(data, control, champ), budget=read_json(ROOT / 'runs/budget.json')))
    write_json(ROOT / 'runs/frozen.json', dict(created_unix=time.time(), development_sha256=sha(ROOT / 'runs/development.json'),
                                                selected=[dict(name=r['name']) for r in eligible[:1]], CONF_not_read=True))
    print('FROZEN', [r['name'] for r in eligible[:1]] or 'empty')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['register', 'checks', 'dev'])
    globals()[ap.parse_args().mode]()
