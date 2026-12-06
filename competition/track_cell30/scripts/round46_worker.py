"""Fresh fold training. Reads ONLY that fold's sanitized CSV, never heldout labels."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import sys, json, time, hashlib, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from round46_holdout import prepare, sanitize, FOLDS, SEEDS, CONTEXT, H, TRAIN_END, INFER
import small_lstm as small

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('r44_training', ROOT / 'r44_training.py')
r44 = importlib.util.module_from_spec(spec); spec.loader.exec_module(r44)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


class Bank:
    forecast_batch = small.Bank.forecast_batch

    def __init__(self, values, dates, fold, mode, prepared=None):
        self.origin = INFER; self.device = 'cuda'
        state = prepare(values, dates, fold) if prepared is None else prepared
        self.state = state; self.scale = state['scale']; self.global_scale = state['global_scale']
        self.leads = state['leads']; self.counts = state['counts']
        observed, weekdays = state['observed'], state['weekdays']
        weights = np.ones(TRAIN_END)
        if mode == 'weekday': weights[~weekdays] = 0
        elif mode == 'weekend': weights[~weekdays] = 4
        else: assert mode == 'equal'
        self.target_ids = np.flatnonzero(observed & (self.counts > 0) & (weights > 0))
        self.probabilities = weights[self.target_ids] / weights[self.target_ids].sum()
        self.weekend_sampling_mass = float(self.probabilities[~weekdays[self.target_ids]].sum())
        phase = np.asarray(dates.hour * 60 + dates.minute) * 2 * np.pi / 1440
        clock = np.stack([np.sin(phase), np.cos(phase), np.zeros(len(dates))], -1).astype('float32')
        # Zeros are inaccessible placeholders: every eligible input interval was checked exhaustively.
        prefix = np.nan_to_num(state['prefix'], nan=0.)
        z = np.log1p(prefix / self.scale)
        x = np.stack([z, np.broadcast_to(clock[:INFER, 0, None], z.shape),
                      np.broadcast_to(clock[:INFER, 1, None], z.shape)], -1).astype('float32')
        self.x = torch.tensor(x, device='cuda')
        self.truth = torch.tensor(prefix, dtype=torch.float32, device='cuda')
        self.sc = torch.tensor(self.scale, dtype=torch.float32, device='cuda')
        self.clock = torch.tensor(clock, device='cuda')

    def batch(self, rng):
        target = rng.choice(self.target_ids, small.BATCH, p=self.probabilities)
        slot = (rng.random(small.BATCH) * self.counts[target]).astype(int)
        lead = self.leads[target, slot].astype(int)
        start = target - lead
        cells = rng.integers(0, 30, small.BATCH)
        rows = torch.tensor(start[:, None] - CONTEXT + np.arange(CONTEXT), device='cuda')
        c = torch.tensor(cells, device='cuda'); t = torch.tensor(target, device='cuda')
        known = torch.cat([self.clock[t], torch.tensor(lead[:, None] / 288, dtype=torch.float32, device='cuda')], -1)
        return (self.x[rows, c[:, None]], c, known, self.sc[c]), self.truth[t, c]


def main():
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False; torch.backends.cuda.matmul.allow_tf32 = False
    plan = json.loads((ROOT / 'plan.json').read_text())
    records = []; tick = time.perf_counter()
    for fold, (lo, hi) in enumerate(FOLDS):
        path = ROOT / f'fold{fold}_train_SANITIZED.csv'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == plan['folds'][fold]['sanitized_sha256']
        table = pd.read_csv(path); values = table.iloc[:, 1:].to_numpy(float)
        assert np.isnan(values[lo:hi]).all()
        dates = pd.date_range(pd.to_datetime(table.iloc[0, 0]), periods=INFER + H, freq='5min')
        banks = {mode: Bank(values, dates, fold, mode) for mode in ('weekday', 'equal', 'weekend')}
        mutated = values.copy(); mutated[lo:hi] = 1e12
        other = Bank(mutated, dates, fold, 'weekend')
        for name in ('x', 'truth', 'sc', 'clock'):
            assert torch.equal(getattr(other, name), getattr(banks['weekend'], name))
        for seed in SEEDS:
            folder = ROOT / f'runs/fold{fold}/s{seed}'
            if (folder / 'complete.json').exists():
                records.append(json.loads((folder / 'complete.json').read_text())); continue
            started = time.perf_counter()
            torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            model = small.Model().cuda()
            base_curves = r44.train_steps(model, banks['weekday'], plan['base_steps'], seed)
            initial = {n: v.detach().clone() for n, v in model.state_dict().items()}
            anchor = {n: p.detach().clone() for n, p in model.head.named_parameters()}
            folder.mkdir(parents=True, exist_ok=True)
            torch.save(dict(state_dict=initial, scale=banks['weekday'].scale.tolist(), fold=fold, seed=seed), folder / 'weekday_base.pt')
            branches = {}
            for mode in ('equal', 'weekend'):
                model = small.Model().cuda(); model.load_state_dict(initial)
                bank = banks[mode]
                curves = r44.train_steps(model, bank, plan['head_steps'], seed + 10000, True, anchor)
                p = small.infer(model, bank)
                assert p.shape == (H, 30) and np.isfinite(p).all() and (p >= 0).all()
                dest = folder / mode; dest.mkdir(exist_ok=True)
                np.save(dest / 'prediction.npy', p)
                torch.save(dict(state_dict=model.state_dict(), scale=bank.scale.tolist(), fold=fold, seed=seed), dest / 'model.pt')
                restored = small.Model().cuda()
                restored.load_state_dict(torch.load(dest / 'model.pt', weights_only=True)['state_dict'])
                np.testing.assert_array_equal(small.infer(restored, bank), p)
                if mode == 'weekend': np.testing.assert_array_equal(small.infer(restored, other), p)
                assert all(torch.equal(v, initial[n]) for n, v in model.state_dict().items() if not n.startswith('head.'))
                branches[mode] = dict(curves=curves, weekend_sampling_mass=bank.weekend_sampling_mass,
                    eligible_targets=len(bank.target_ids), reload_equal=True, frozen_encoder=True)
            record = dict(fold=fold, seed=seed, seconds=time.perf_counter()-started,
                base_curves=base_curves, branches=branches, initialized_from_random=True,
                heldout_excluded_from_all_targets_and_inputs=True, exhaustive_pairs_checked=banks['equal'].state['eligible_pairs'],
                heldout_mutation_features_and_prediction_equal=True, input_sha256=plan['folds'][fold]['sanitized_sha256'])
            write(folder / 'complete.json', record); records.append(record)
            print('COMPLETE', fold, seed, round(record['seconds'], 2), flush=True)
            del model, restored; torch.cuda.empty_cache()
    write(ROOT / 'complete.json', dict(records=records, fresh_base_runs=20, adapted_heads=40,
        seconds=time.perf_counter()-tick, torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(), python=sys.version, automatic_submission=False))
    print('ALL COMPLETE', flush=True)


if __name__ == '__main__': main()
