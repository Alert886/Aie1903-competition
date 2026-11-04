"""Round 62 GPU worker: Sunday-purged weekday-only context & truncated weekday window inference on RTX 5090."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import sys, json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path('/root/aie1903_round62')
R48 = Path('/root/aie1903_round48')
ORIGINS = (336, 625, 861, 1150, 1439)
H = 289
CELLS = 30
MODES = ('wk_full', 'wk_576', 'asinh_wk_full')


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_weekday_context(values, timestamps, origin, mode):
    v = np.asarray(values[:origin], float).copy()
    assert v.shape == (origin, CELLS) and np.isfinite(v).all()
    # Sunday ends at row 289 (2024-12-01 23:55). Rows >= 290 are pure weekdays.
    wk_start = 290 if origin >= 578 else 0
    if mode in ('wk_full', 'asinh_wk_full'):
        start_idx = wk_start
    elif mode == 'wk_576':
        start_idx = max(wk_start, origin - 576)
    else:
        raise ValueError(mode)
    sub = v[start_idx:origin].copy()
    scale = np.maximum(sub.mean(0), 1.0)
    if mode == 'asinh_wk_full':
        x = np.arcsinh(sub / scale)
    else:
        x = sub
    t0 = pd.to_datetime(timestamps.iloc[start_idx])
    stamps = pd.date_range(t0, periods=len(sub) + H, freq='5min')
    minutes = np.asarray(stamps.hour * 60 + stamps.minute)
    clock = np.stack([np.sin(2.0 * np.pi * minutes / 1440.0), np.cos(2.0 * np.pi * minutes / 1440.0)]).astype(np.float32)
    return x.astype(np.float32), clock, stamps, dict(mode=mode, start_idx=int(start_idx), scale=scale)


def invert_output(raw_q, meta):
    q = np.asarray(raw_q, float)
    if meta['mode'] == 'asinh_wk_full':
        q = np.sinh(q) * meta['scale'][None, None, :]
    q = np.sort(np.maximum(q, 0.0), axis=0)
    assert q.shape[1:] == (H, CELLS) and np.isfinite(q).all()
    return q


def run_family(family, weights_path):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    plan = json.loads((R48 / 'plan.json').read_text())
    if family == 'timesfm':
        from timesfm3 import ModelConfig, TimesFM3Evaluator
        model = TimesFM3Evaluator(ModelConfig(checkpoint_path=weights_path, per_core_batch_size=4, device='cuda'))
        levels = np.arange(1, 10) / 10
    elif family == 'chronos':
        from chronos import Chronos2Pipeline
        model = Chronos2Pipeline.from_pretrained(weights_path, local_files_only=True, device_map='cuda')
        levels = np.arange(1, 10) / 10
    elif family == 't0gamma':
        from t0 import T0Forecaster
        model = T0Forecaster.from_pretrained(weights_path, local_files_only=True, token=False).cuda().eval()
        levels = np.array([0.01, *[i / 20 for i in range(1, 20)], 0.99])
    elif family == 'timestral':
        from timestral import TimestralForecaster
        model = TimestralForecaster.from_pretrained(weights_path, device='cuda', local_files_only=True)
        levels = None
    else:
        raise ValueError(family)

    for item in plan['origins']:
        o = item['origin']
        p_path = R48 / f'prefix_{o}.csv'
        assert sha_file(p_path) == item['sha256']
        table = pd.read_csv(p_path)
        values = table.iloc[:, 1:].to_numpy(float)
        timestamps = table.iloc[:, 0]

        for mode in MODES:
            out_dir = ROOT / f'foundation/{family}/{mode}/{o}'
            if (out_dir / 'complete.json').exists():
                continue
            tick = time.perf_counter()
            x, clock, stamps, meta = prepare_weekday_context(values, timestamps, o, mode)
            len_x = len(x)

            with torch.inference_mode():
                if family == 'timesfm':
                    res = list(model.predict_batch(
                        contexts=[x.T],
                        horizon=H,
                        past_future_covariates=[clock.copy()],
                        return_quantiles=True,
                        use_symmetric_averaging=False,
                        make_positive=True,
                        sort_quantiles=True,
                        use_znorm=False,
                        padding_mode='none',
                    ))[0]
                    raw_q = np.asarray(res.quantiles).transpose(2, 1, 0)
                    q_levels = levels
                elif family == 'chronos':
                    frames, future = [], []
                    for c_idx in range(CELLS):
                        frames.append(pd.DataFrame(dict(
                            id=str(c_idx), timestamp=stamps[:len_x], target=x[:, c_idx],
                            sin_tod=clock[0, :len_x], cos_tod=clock[1, :len_x],
                        )))
                        future.append(pd.DataFrame(dict(
                            id=str(c_idx), timestamp=stamps[len_x:],
                            sin_tod=clock[0, len_x:], cos_tod=clock[1, len_x:],
                        )))
                    res = model.predict_df(
                        pd.concat(frames), future_df=pd.concat(future),
                        prediction_length=H, quantile_levels=levels.tolist(),
                        id_column='id', timestamp_column='timestamp', target='target',
                        context_length=2048, batch_size=96, cross_learning=False,
                    )
                    raw_q = np.stack([
                        res.pivot(index='timestamp', columns='id', values=str(lv) if str(lv) in res else lv)
                        .reindex(index=stamps[len_x:], columns=[str(c_idx) for c_idx in range(CELLS)]).to_numpy()
                        for lv in levels
                    ])
                    q_levels = levels
                elif family == 't0gamma':
                    res = model.predict(
                        torch.tensor(x.T[None], device='cuda'),
                        horizon=H,
                        quantile_levels=levels.tolist(),
                        future_covariates=torch.tensor(clock[None], device='cuda'),
                        trim_leading_missing=True,
                        symmetric_averaging=True,
                        clip_nonnegative=True,
                        snap_integers=False,
                    )
                    raw_q = res.quantiles.detach().float().cpu().numpy().reshape(CELLS, H, -1).transpose(2, 1, 0)
                    q_levels = levels
                elif family == 'timestral':
                    res = model.forecast(x.T[None], prediction_length=H, known_covariates=clock[None])
                    raw_q = res.quantiles.detach().float().cpu().numpy().reshape(CELLS, H, -1).transpose(2, 1, 0)
                    q_levels = np.asarray(res.quantile_levels, float)

            q = invert_output(raw_q, meta)
            out_dir.mkdir(parents=True, exist_ok=True)
            np.save(out_dir / 'quantiles.npy', q)
            write(out_dir / 'complete.json', dict(
                family=family, mode=mode, origin=o, start_idx=meta['start_idx'],
                levels=q_levels.tolist(), seconds=time.perf_counter() - tick,
                input_sha256=item['sha256'], max_observation=o - 1,
            ))
            print('WK_FOUNDATION_OK', family, mode, o, f"start={meta['start_idx']}", round(time.perf_counter() - tick, 2), flush=True)


if __name__ == '__main__':
    run_family(sys.argv[1], sys.argv[2])
