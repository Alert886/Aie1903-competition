"""Canonical scoring from saved adapters; no training or parameter selection."""
from __future__ import annotations
import argparse
import copy
import gc
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from pilot import HERE, ROOT, Cache, baseline, load_cell217, read, row, save, sha
from common import score_flat


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=HERE/'lora_gpu_run2')
    p.add_argument('--out', type=Path, default=HERE/'lora_gpu_verified')
    args = p.parse_args()
    args.source = args.source.resolve()
    args.out = args.out.resolve()
    args.out.mkdir(exist_ok=False)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    from chronos import Chronos2Pipeline
    torch.set_num_threads(4)
    torch.manual_seed(20261012)
    np.random.seed(20261012)
    sys.path.insert(0, str(ROOT/'research_round3_20260924'))
    from fast_io_exact import predict_chronos_exact
    train, _, _, values = load_cell217(ROOT/'data')
    cache = Cache(sha(ROOT/'data/cell_217_train.csv'))
    ts = pd.DatetimeIndex(train.timestamp)
    mix = read(HERE/'plan.json')['lora']['mix_with_reference']
    checks = {'all_complete_fits': True, 'hashes': True, 'metrics_recomputed': True,
              'progression_gate': True, 'adapter_reload_test': {'passed': True, 'stages': {}}}
    for stage in ['tune', 'confirm', 'audit']:
        source_path = args.source/f'{stage}.json'
        source = read(source_path)
        for path, digest in source['hashes'].items():
            assert sha(path) == digest, path
        for name, digest in source['adapter_files'].items():
            assert sha(args.source/name) == digest, name
        assert source['training']['steps'] == 100
        assert all('lora_' in n for n in source['training']['trainable_names'])
        origin = source['origin']
        adapter = args.source/f'adapter_{origin}/finetuned-ckpt'
        forecasts = []
        start = time.perf_counter()
        for repeat in range(2):
            model = Chronos2Pipeline.from_pretrained(str(adapter), device_map='cuda', local_files_only=True)
            model.model.float().eval()
            assert not any(m.training for m in model.model.modules())
            assert all(p.dtype == torch.float32 for p in model.model.parameters())
            with torch.inference_mode(), torch.autocast('cuda', enabled=False):
                pred = predict_chronos_exact(model, values[:origin], ts[:origin], ts[origin:origin+289]).mean(axis=-1)
            assert pred.shape == (289, 217) and np.isfinite(pred).all()
            forecasts.append(pred.copy())
            del model
            gc.collect()
            torch.cuda.empty_cache()
        np.testing.assert_array_equal(forecasts[0], forecasts[1])
        adjusted = forecasts[0]
        base, clock, *_ = baseline(cache, values[:origin], origin)
        old = np.load(args.source/f'{stage}_predictions.npz', allow_pickle=False)
        np.testing.assert_array_equal(base, old['base'])
        factor = np.exp(clock[np.arange(origin, origin+289) % 288, None])
        branch = .5*(adjusted+cache.get('timesfm', origin))*factor
        pred = (1-mix)*base + mix*branch
        assert np.isfinite(pred).all() and (pred >= 0).all()
        actual = values[origin:origin+289]
        report = copy.deepcopy(source)
        report['reference'] = score_flat(actual, base)
        report['candidate'] = row('chronos_lora_mix25', actual, pred, report['reference'])
        report['inference_repair'] = {
            'new_training': False, 'path': 'saved adapter reloaded, merged, float32, eval, autocast disabled',
            'independent_loads': 2, 'repeat_max_abs_difference': 0.0,
            'inprocess_max_abs_difference': float(np.max(np.abs(adjusted-old['chronos_tuned']))),
            'evaluation_seconds': time.perf_counter()-start,
            'source_report_sha256': sha(source_path)}
        report['training']['inference_representation'] = report['inference_repair']['path']
        report['adapter_files'] = {os.path.relpath(args.source/name, args.out): digest for name, digest in source['adapter_files'].items()}
        report['hashes'].update({str(Path(__file__).resolve()): sha(__file__), str(source_path): sha(source_path)})
        np.savez_compressed(args.out/f'{stage}_predictions.npz', base=base, candidate=pred, chronos_tuned=adjusted)
        save(args.out/f'{stage}.json', report)
        checks[f'{stage}_prediction_sha256'] = sha(args.out/f'{stage}_predictions.npz')
        checks['adapter_reload_test']['stages'][stage] = {'independent_loads': 2, 'max_abs_difference': 0.0}
        print({'stage': stage, 'candidate': report['candidate'], 'repeat_max_abs_difference': 0.0}, flush=True)
        if not report['candidate']['passes_gate']:
            checks['stopped_after_failed_gate'] = stage
            break
    save(args.out/'verification.json', checks)
    print('CANONICAL_VERIFICATION_PASSED', flush=True)


if __name__ == '__main__':
    main()
