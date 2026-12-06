"""Short, zero-shot GPU inference on aggregated inputs; does not score labels."""
from __future__ import annotations
import argparse
import hashlib
import os
import sys
import time
import importlib.metadata as md
from pathlib import Path
import numpy as np
import pandas as pd
from methods import HERE, ROOT, Cache, load_cell217, read, save, sha


def disaggregate(history, origin, coarse, shape_mix):
    offset = origin % 3
    starts = np.arange(offset, origin, 3)
    blocks = history[offset:].reshape(-1,3,history.shape[1])
    shape = blocks/blocks.mean(axis=1,keepdims=True)
    future_starts = origin+3*np.arange(len(coarse))
    profiles = np.stack([np.median(shape[starts % 288 == s % 288], axis=0) for s in future_starts])
    profiles = (1-shape_mix)+shape_mix*profiles
    profiles /= profiles.mean(axis=1, keepdims=True)
    expanded = coarse[:,None,:]*profiles
    np.testing.assert_allclose(expanded.mean(axis=1), coarse, rtol=1e-12)
    return expanded.reshape(-1,history.shape[1])[:289]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--origins', type=int, nargs='+', default=[576,864,1152])
    p.add_argument('--model', type=Path, default=Path('/root/aie1903_lstm_20261012/models/chronos-2'))
    args = p.parse_args()
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    from chronos import Chronos2Pipeline
    sys.path.insert(0,str(ROOT/'research_round3_20260924'))
    from fast_io_exact import predict_chronos_exact
    torch.set_num_threads(4)
    torch.manual_seed(20261012)
    assert torch.cuda.mem_get_info()[0] > 4*1024**3
    train, _, _, values = load_cell217(ROOT/'data')
    cache = Cache(sha(ROOT/'data/cell_217_train.csv'))
    for name,digest in cache.manifest['provenance']['weights']['chronos'].items():
        assert sha(args.model/name)==digest
    model = Chronos2Pipeline.from_pretrained(str(args.model),device_map='cuda',local_files_only=True)
    model.model.float().eval()
    assert not any(m.training for m in model.model.modules())
    ts = pd.DatetimeIndex(train.timestamp)
    out = HERE/'gpu'; out.mkdir(exist_ok=True)
    plan = read(HERE/'plan.json')
    for origin in args.origins:
        if (out/f'{origin}.json').exists():
            raise FileExistsError(origin)
        history = values[:origin].copy()
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        future = pd.date_range(ts[origin-1]+pd.Timedelta(minutes=5), periods=289, freq='5min')
        with torch.inference_mode(), torch.autocast('cuda', enabled=False):
            fresh = predict_chronos_exact(model, history, ts[:origin], future).mean(-1)
            np.testing.assert_allclose(fresh, cache.get('chronos',origin), rtol=1e-6, atol=.1)
            offset = origin % 3
            coarse_history = history[offset:].reshape(-1,3,217).mean(axis=1)
            coarse_ts = ts[offset+1:origin:3]
            coarse_future = pd.date_range(future[0]+pd.Timedelta(minutes=5),periods=97,freq='15min')
            coarse = predict_chronos_exact(model,coarse_history,coarse_ts,coarse_future).mean(-1)
            total = predict_chronos_exact(model,history.sum(axis=1,keepdims=True),ts[:origin],future).mean(-1)
            if origin == args.origins[0]:
                repeat = predict_chronos_exact(model,coarse_history,coarse_ts,coarse_future).mean(-1)
                np.testing.assert_array_equal(coarse,repeat)
        expanded = disaggregate(history,origin,coarse,plan['chronos_15min']['history_shape_mix'])
        np.savez_compressed(out/f'{origin}.npz',chronos_15min=expanded,chronos_15min_coarse=coarse,chronos_total=total)
        record = {'origin':origin,'history_sha256':hashlib.sha256(history.tobytes()).hexdigest(),
                  'prediction_sha256':sha(out/f'{origin}.npz'),'model_weights':cache.manifest['provenance']['weights']['chronos'],
                  'source_sha256':sha(__file__),'plan_sha256':sha(HERE/'plan.json'),
                  'fresh_baseline_max_abs_difference':float(np.max(np.abs(fresh-cache.get('chronos',origin)))),
                  'seconds':time.perf_counter()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                  'new_training':False,'first_origin_repeated_exactly':args.origins[0],
                  'versions':{n:md.version(n) for n in ['torch','chronos-forecasting','numpy','pandas']}}
        save(out/f'{origin}.json',record)
        print(record,flush=True)


if __name__ == '__main__': main()
