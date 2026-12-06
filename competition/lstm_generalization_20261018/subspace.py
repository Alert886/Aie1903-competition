"""Pure, same-prefix LSTM continuation with a restricted trainable subspace.

Training imports original-data components and own checkpoint weights only.
Prediction caches and validation labels are used only by evaluate.py.
"""
import argparse, gc, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
PREVIOUS = PROJECT / 'lstm_refine_20261018'
sys.path.insert(0, str(PREVIOUS))
import reconstruction as r

STARTS = ['normal_supervised', 'point_pretrain600']
MODES = ['full', 'head', 'linear']
CHECKPOINTS = [100, 300, 500]  # additional updates, after original forecast step 100
DEV = [720, 864, 1008]
CONF = [576, 1152, 1439]
ALL = [576, 720, 864, 1008, 1152, 1439, 1728]
SEEDS = [42, 1903, 2026]


def checkpoint(start, seed, origin):
    return PREVIOUS / f'runs/ssl_models/{start}/{seed}/{origin}/step0100.pt'


def source_paths():
    return [ROOT/'subspace.py', ROOT/'evaluate.py', ROOT/'protocol.json',
            PREVIOUS/'reconstruction.py', PREVIOUS/'ssl_protocol.json',
            PROJECT/'lstm_accuracy_next/accuracy.py',
            PROJECT/'lstm_pure_next/pure_lstm.py',
            PROJECT/'lstm_scratch/lstm_lab/core.py']


def stamp():
    return {str(p.relative_to(PROJECT)).replace('\\', '/'): r.sha(p) for p in source_paths()}


def validate():
    assert stamp() == r.read_json(ROOT/'runs/registration.json')['sources']
    protocol = r.read_json(ROOT/'protocol.json')
    assert r.Data().fingerprint == protocol['data_fingerprint']
    return protocol


def load_start(start, seed, origin, device='cpu'):
    assert start in STARTS and seed in SEEDS and origin in ALL
    protocol = validate()
    path = checkpoint(start, seed, origin)
    key = str(path.relative_to(PROJECT)).replace('\\', '/')
    assert r.sha(path) == protocol['starting_weights_sha256'][key]
    cp = torch.load(path, map_location=device, weights_only=True)
    assert cp['step'] == 100 and cp['identity']['origin'] == origin
    assert cp['identity']['source'] == r.source_hash()
    assert cp['identity']['data'] == protocol['data_fingerprint']
    cfg = r.Config(**cp['config'])
    assert cfg.name == start and cfg.seed == seed and not cfg.supervised_mask
    model = r.Model(cfg).to(device)
    model.load_state_dict(cp['state_dict'])
    return model


def restrict(model, mode):
    assert mode in MODES
    names = []
    for name, parameter in model.named_parameters():
        active = ((mode == 'full' and not name.startswith('reconstruction_head.'))
                  or (mode == 'head' and name.startswith('head.'))
                  or (mode == 'linear' and name.startswith('head.3.')))
        parameter.requires_grad_(active)
        if active:
            names.append(name)
    assert names
    # Keep every module in training mode: freezing must not switch off dropout.
    model.train()
    return names


def schedule(seed, origin, count, windows, steps):
    # A separate CPU generator prevents optimizer/autograd behavior changing batches.
    generator = torch.Generator(device='cpu').manual_seed(seed * 100000 + origin)
    return torch.randint(count, (steps, windows), generator=generator)


def dropout_rng(seed, origin, extra_step, device):
    # Re-seeding each forward fixes the stream even if backward consumes RNG.
    value = seed * 10000000 + origin * 1000 + extra_step
    torch.manual_seed(value)
    if str(device).startswith('cuda'):
        torch.cuda.manual_seed_all(value)
    return value


def folder(start, mode, seed, origin):
    return ROOT / f'runs/models/{start}/{mode}/{seed}/{origin}'


class Ledger:
    def __enter__(self):
        self.path = ROOT/'runs/budget.json'
        self.state = r.read_json(self.path) if self.path.exists() else {
            'cap_seconds': 3600, 'charged_seconds': 0., 'events': []}
        assert 'active' not in self.state, 'Resolve interrupted reservation before resuming'
        self.begin = time.perf_counter()
        self.state['active'] = {'epoch': time.time(), 'pid': os.getpid()}
        r.write_json(self.path, self.state)
        return self

    def check(self):
        if self.state['charged_seconds'] + time.perf_counter() - self.begin > self.state['cap_seconds']:
            raise RuntimeError('Registered stage ceiling reached; no partial-result reselection')

    def __exit__(self, typ, value, tb):
        seconds = time.perf_counter() - self.begin
        self.state['charged_seconds'] += seconds
        self.state.pop('active')
        self.state['events'].append({'seconds': seconds, 'complete': typ is None, 'epoch': time.time()})
        r.write_json(self.path, self.state)


def train(start, mode, seed, origin, device='cuda'):
    protocol = validate()
    if origin not in DEV or seed != 42:
        frozen = r.read_json(ROOT/'runs/frozen.json')
        assert frozen['sources'] == stamp() and frozen['candidates'], 'No eligible DEV candidate'
        assert any(c['start'] == start and (c['mode'] == mode or mode == 'full') for c in frozen['candidates'])
    r.runtime(seed)
    model = load_start(start, seed, origin, device)
    cfg = model.cfg
    active_names = restrict(model, mode)
    active = [p for p in model.parameters() if p.requires_grad]
    data = r.Data()
    bank = r.Bank(data, origin, cfg, device)
    indices = schedule(seed, origin, len(bank.origins)-1, cfg.windows, max(CHECKPOINTS))
    identity = {'sources': stamp(), 'start': start, 'mode': mode, 'seed': seed,
                'origin': origin, 'starting_checkpoint': r.sha(checkpoint(start, seed, origin)),
                'additional_checkpoints': CHECKPOINTS, 'data': data.fingerprint,
                'sampler_sha256': hashlib.sha256(indices.numpy().tobytes()).hexdigest()}
    out = folder(start, mode, seed, origin)
    if (out/'complete.json').exists():
        assert r.read_json(out/'complete.json')['identity'] == identity
        return
    assert not any(out.glob('step*.pt')), 'Do not overwrite an interrupted partial run'
    out.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(active, lr=cfg.lr, weight_decay=.01)
    frozen_initial = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    losses = []
    records = []
    with Ledger() as ledger:
        if str(device).startswith('cuda'):
            torch.cuda.reset_peak_memory_stats()
        for step in range(1, max(CHECKPOINTS)+1):
            ledger.check()
            model.train()
            batch = bank.batch(indices[step-1].to(device))
            dropout_rng(seed, origin, step, device)
            optimizer.zero_grad(set_to_none=True)
            loss = r.forecast_loss(model(batch), batch, cfg, bank.scales)
            assert torch.isfinite(loss)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(active, 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
            if step in CHECKPOINTS:
                for name, p in model.named_parameters():
                    if name in frozen_initial:
                        assert torch.equal(p, frozen_initial[name]), name
                prediction = r.infer(model, bank)
                assert prediction.shape == (289, 217) and np.isfinite(prediction).all() and (prediction >= 0).all()
                np.save(out/f'prediction{step:04}.npy', prediction)
                torch.save({'config': vars(cfg), 'state_dict': model.state_dict(),
                            'identity': identity, 'extra_step': step}, out/f'step{step:04}.pt')
                row = {'extra_step': step, 'total_forecast_steps': 100+step,
                       'total_updates_including_original_pretrain': cfg.pretrain_steps+100+step,
                       'train_loss_last100': float(np.mean(losses[-100:])),
                       'last_grad_norm_before_clip': float(norm),
                       'elapsed_seconds': time.perf_counter()-ledger.begin}
                records.append(row)
                print(json.dumps({'start': start, 'mode': mode, 'seed': seed, 'origin': origin, **row}), flush=True)
        r.write_json(out/'complete.json', {'identity': identity, 'history': records,
            'trainable_names': active_names, 'trainable_parameters': sum(p.numel() for p in active),
            'total_parameters': sum(p.numel() for p in model.parameters()),
            'frozen_parameters_bitwise_unchanged': True, 'environment': r.environment(),
            'peak_cuda_bytes': torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else 0})
    del model, bank
    gc.collect()
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()


def verify():
    """CPU-only correctness, no selection metrics or confirmation predictions."""
    validate()
    r.runtime(42)
    origin = 720
    data = r.Data()
    altered = r.Data()
    altered.values[origin:] *= 17
    reports = []
    for start in STARTS:
        first_output = None
        model = load_start(start, 42, origin)
        cfg = model.cfg
        bank = r.Bank(data, origin, cfg, 'cpu')
        other = r.Bank(altered, origin, cfg, 'cpu')
        ids = schedule(42, origin, len(bank.origins)-1, 1, 3)
        for row in [ids[0], torch.tensor([len(bank.origins)-2])]:
            for k, v in bank.batch(row).items():
                torch.testing.assert_close(v, other.batch(row)[k], rtol=0, atol=0)
        for k, v in bank.batch(predict=True).items():
            torch.testing.assert_close(v, other.batch(predict=True)[k], rtol=0, atol=0)
        assert bank.scales == other.scales
        np.testing.assert_array_equal(r.infer(model, bank), r.infer(model, other))
        np.testing.assert_array_equal(r.seasonal(data.values, origin)[0], r.seasonal(data.values, origin)[288])
        for mode in MODES:
            model = load_start(start, 42, origin)
            active_names = restrict(model, mode)
            before = {n: p.detach().clone() for n, p in model.named_parameters()}
            active = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(active, lr=cfg.lr, weight_decay=.01)
            assert {id(p) for g in optimizer.param_groups for p in g['params']} == {id(p) for p in active}
            nonzero = set()
            loss_values = []
            for i in range(3):
                model.train()
                dropout_rng(42, origin, i+1, 'cpu')
                b = bank.batch(ids[i])
                output = model(b)
                if i == 0:
                    if first_output is None:
                        first_output = {k: v.detach().clone() for k, v in output.items()}
                    else:
                        for k, v in output.items():
                            torch.testing.assert_close(v.detach(), first_output[k], rtol=0, atol=0)
                optimizer.zero_grad(set_to_none=True)
                loss = r.forecast_loss(output, b, cfg, bank.scales)
                assert torch.isfinite(loss)
                loss.backward()
                for name, p in model.named_parameters():
                    if p.requires_grad:
                        assert p.grad is not None and torch.isfinite(p.grad).all(), name
                        if torch.any(p.grad != 0):
                            nonzero.add(name)
                    else:
                        assert p.grad is None, name
                torch.nn.utils.clip_grad_norm_(active, 1., error_if_nonfinite=True)
                optimizer.step()
                loss_values.append(float(loss.detach()))
            changed = [n for n, p in model.named_parameters() if not torch.equal(p, before[n])]
            assert set(changed) == set(active_names) == nonzero
            prediction = r.infer(model, bank)
            save = ROOT/f'runs/cpu_checks/{start}_{mode}.pt'
            save.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save)
            restored = r.Model(cfg)
            restored.load_state_dict(torch.load(save, map_location='cpu', weights_only=True))
            np.testing.assert_array_equal(prediction, r.infer(restored, bank))
            np.testing.assert_array_equal(prediction, r.infer(restored, other))
            reports.append({'start': start, 'mode': mode,
                'trainable_parameters': sum(p.numel() for p in active),
                'total_parameters': sum(p.numel() for p in model.parameters()),
                'trainable_names': active_names, 'three_step_training_losses': loss_values,
                'all_selected_have_finite_nonzero_grad_and_change': True,
                'all_frozen_bitwise_unchanged': True,
                'same_initial_dropout_forward_across_modes': True,
                'all_training_and_prediction_prefix_tensors_equal': True,
                'lag289_safe': True, 'fixed_weight_reload_exact': True})
    r.write_json(ROOT/'runs/cpu_verification.json', {'sources': stamp(), 'device': 'cpu',
        'no_dev_scoring_or_confirmation_values': True, 'checks': reports, 'environment': r.environment()})
    print(json.dumps([{'start': x['start'], 'mode': x['mode'],
                      'trainable_parameters': x['trainable_parameters'], 'passed': True} for x in reports]), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['verify', 'screen', 'train'])
    parser.add_argument('--start', choices=STARTS, default=STARTS[0])
    parser.add_argument('--mode', choices=MODES, default='full')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--origin', type=int, default=720)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    if args.command == 'verify':
        verify()
    elif args.command == 'screen':
        for start in STARTS:
            for mode in MODES:
                for origin in DEV:
                    train(start, mode, 42, origin, args.device)
    else:
        train(args.start, args.mode, args.seed, args.origin, args.device)
