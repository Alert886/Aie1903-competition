"""Train the six double-holdout R45 ensembles, with no heldout values accessible to each fit."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import json, time, hashlib, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import round46_worker as training
from round47_protocol import prepare, FOLDS, SEEDS, INFER, H

ROOT = Path(__file__).resolve().parent


def main():
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False; torch.backends.cuda.matmul.allow_tf32 = False
    plan = json.loads((ROOT / 'plan.json').read_text())
    records = []; tick = time.perf_counter()
    for item in plan['pairs']:
        pair, tag = item['pair'], item['tag']; path = ROOT / f'{tag}_SANITIZED.csv'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256']
        table = pd.read_csv(path); values = table.iloc[:, 1:].to_numpy(float)
        for f in pair:
            lo, hi = FOLDS[f]; assert np.isnan(values[lo:hi]).all()
        dates = pd.date_range(pd.to_datetime(table.iloc[0, 0]), periods=INFER + H, freq='5min')
        state = prepare(values, dates, pair)
        banks = {mode: training.Bank(values, dates, None, mode, prepared=state) for mode in ('weekday', 'equal', 'weekend')}
        changed = values.copy()
        for f in pair:
            lo, hi = FOLDS[f]; changed[lo:hi] = 1e12
        other = training.Bank(changed, dates, None, 'weekend', prepared=prepare(changed, dates, pair))
        for name in ('x', 'truth', 'sc', 'clock'):
            assert torch.equal(getattr(other, name), getattr(banks['weekend'], name))
        for seed in SEEDS:
            folder = ROOT / f'runs/{tag}/s{seed}'
            if (folder / 'complete.json').exists():
                records.append(json.loads((folder / 'complete.json').read_text())); continue
            started = time.perf_counter(); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            model = training.small.Model().cuda()
            curves = training.r44.train_steps(model, banks['weekday'], plan['base_steps'], seed)
            initial = {n: v.detach().clone() for n, v in model.state_dict().items()}
            anchor = {n: p.detach().clone() for n, p in model.head.named_parameters()}
            folder.mkdir(parents=True, exist_ok=True)
            torch.save(dict(state_dict=initial, scale=banks['weekday'].scale.tolist(), pair=pair, seed=seed), folder / 'weekday_base.pt')
            branches = {}
            for mode in ('equal', 'weekend'):
                model = training.small.Model().cuda(); model.load_state_dict(initial); bank = banks[mode]
                head_curves = training.r44.train_steps(model, bank, plan['head_steps'], seed+10000, True, anchor)
                pred = training.small.infer(model, bank)
                assert pred.shape == (H, 30) and np.isfinite(pred).all() and (pred >= 0).all()
                dest = folder / mode; dest.mkdir(exist_ok=True); np.save(dest / 'prediction.npy', pred)
                torch.save(dict(state_dict=model.state_dict(), scale=bank.scale.tolist(), pair=pair, seed=seed), dest / 'model.pt')
                restored = training.small.Model().cuda()
                restored.load_state_dict(torch.load(dest / 'model.pt', weights_only=True)['state_dict'])
                np.testing.assert_array_equal(training.small.infer(restored, bank), pred)
                if mode == 'weekend': np.testing.assert_array_equal(training.small.infer(restored, other), pred)
                assert all(torch.equal(v, initial[n]) for n, v in model.state_dict().items() if not n.startswith('head.'))
                branches[mode] = dict(curves=head_curves, eligible_targets=len(bank.target_ids),
                    weekend_sampling_mass=bank.weekend_sampling_mass, reload_equal=True, frozen_encoder=True)
            record = dict(pair=pair, seed=seed, seconds=time.perf_counter()-started, branches=branches,
                base_curves=curves, initialized_from_random=True, excluded_blocks_mutation_invariant=True,
                all_input_intervals_exhaustively_checked=True, input_sha256=item['sha256'])
            training.write(folder / 'complete.json', record); records.append(record)
            print('COMPLETE', tag, seed, round(record['seconds'], 2), flush=True)
    training.write(ROOT / 'complete.json', dict(records=records, fresh_base_runs=30, adapted_heads=60,
        seconds=time.perf_counter()-tick, torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(), python=sys.version, automatic_submission=False))
    print('ALL COMPLETE', flush=True)


if __name__ == '__main__': main()
