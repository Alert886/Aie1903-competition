"""Post-search audit only; never changes predictions, selection or parameters."""
import argparse, hashlib, json
import numpy as np
import torch
import subspace as s
import evaluate as e

r = s.r


def main(device):
    s.validate()
    r.runtime()
    data = r.Data()
    rows = r.read_json(s.ROOT/'runs/all_dev_results.json')
    frozen = r.read_json(s.ROOT/'runs/frozen.json')
    assert frozen['sources'] == s.stamp()
    result = []
    matched = []
    ledger = s.Ledger() if device == 'cuda' else None
    if ledger is not None:
        ledger.__enter__()
    try:
        for start in s.STARTS:
            for origin in s.DEV:
                initial = torch.load(s.checkpoint(start, 42, origin), map_location='cpu', weights_only=True)
                cfg = r.Config(**initial['config'])
                bank = r.Bank(data, origin, cfg, device, training=False)
                sampler_hashes = set()
                for mode in s.MODES:
                    d = s.folder(start, mode, 42, origin)
                    meta = r.read_json(d/'complete.json')
                    assert meta['identity']['sources'] == s.stamp()
                    sampler_hashes.add(meta['identity']['sampler_sha256'])
                    for step in s.CHECKPOINTS:
                        if ledger is not None:
                            ledger.check()
                        cp = torch.load(d/f'step{step:04}.pt', map_location='cpu', weights_only=True)
                        assert cp['identity'] == meta['identity'] and cp['extra_step'] == step
                        model = r.Model(cfg).to(device)
                        model.load_state_dict(cp['state_dict'])
                        selected = set(s.restrict(model, mode))
                        for name, value in cp['state_dict'].items():
                            if name not in selected:
                                assert torch.equal(value, initial['state_dict'][name]), name
                        saved = np.load(d/f'prediction{step:04}.npy')
                        reproduced = r.infer(model, bank)
                        delta = float(np.max(np.abs(saved-reproduced)))
                        # Same-backend CUDA reload must be bitwise exact. CPU inference
                        # can differ across kernels, so record its delta without hiding it.
                        if device == 'cuda':
                            np.testing.assert_array_equal(saved, reproduced)
                        result.append({'start': start, 'origin': origin, 'mode': mode,
                            'extra_step': step, 'max_abs_reload_error': delta,
                            'frozen_parameters_bitwise_unchanged': True,
                            'weight_sha256': r.sha(d/f'step{step:04}.pt'),
                            'prediction_sha256': r.sha(d/f'prediction{step:04}.npy')})
                assert len(sampler_hashes) == 1
        for row in rows:
            scores, baseline, controls, startscores = [], [], [], []
            for origin in s.DEV:
                y = data.values[origin:origin+289]
                scores.append(e.vec(y, np.load(s.folder(row['start'], row['mode'], 42, origin)/f'prediction{row["extra_step"]:04}.npy')))
                baseline.append(e.vec(y, np.load(s.PROJECT/e.BASE/f'{origin}.npy')))
                controls.append(e.vec(y, np.load(s.folder(row['start'], 'full', 42, origin)/f'prediction{row["extra_step"]:04}.npy')))
                startscores.append(e.vec(y, np.load(s.checkpoint(row['start'], 42, origin).parent/'prediction0100.npy')))
            for key, reference in [('vs_pure9', baseline), ('vs_full_reset', controls), ('vs_unchanged100', startscores)]:
                ratios = np.stack(scores)/np.stack(reference)
                np.testing.assert_array_equal(ratios, row[key]['ratios'])
            matched.append(row['id'])
        report = {'sources': s.stamp(), 'auditor_sha256': r.sha(__file__), 'device': device,
                  'frozen_sha256': r.sha(s.ROOT/'runs/frozen.json'),
                  'prediction_count': len(result), 'checks': result,
                  'recomputed_metric_rows': matched, 'shared_sampler_verified': True,
                  'confirmation_evaluated': False}
        r.write_json(s.ROOT/f'runs/audit_{device}.json', report)
        print(json.dumps({'prediction_count': len(result), 'metric_rows': len(matched),
            'max_abs_reload_error': max(x['max_abs_reload_error'] for x in result),
            'frozen_candidates': len(frozen['candidates'])}), flush=True)
    finally:
        if ledger is not None:
            import sys
            ledger.__exit__(*sys.exc_info())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    main(parser.parse_args().device)
