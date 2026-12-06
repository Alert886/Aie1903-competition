"""Round 66 GPU worker for Grid 273: run 7 foundation families on weekday-only (576, 865, 1440) and forward prefixes."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import sys, json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path('/root/aie1903_round66_grid273')
H = 289
CELLS = 273
WK_ORIGINS = (576, 865, 1440)
FWD_ORIGINS = (336, 625, 861, 1150, 1439, 1728)


def sha_file(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def transform_series(v, transform):
    scale = np.maximum(v.mean(0), 1.0)
    if transform == 'log':
        x = np.log1p(v)
    elif transform == 'asinh':
        x = np.arcsinh(v / scale)
    else:
        x = v.copy()
    return x.astype(np.float32), scale


def invert_series(q, transform, scale):
    q = np.asarray(q, float)
    if transform == 'log':
        q = np.expm1(np.clip(q, -30.0, 23.0))
    elif transform == 'asinh':
        q = np.sinh(np.clip(q, -30.0, 30.0)) * scale[None, None, :]
    q = np.sort(np.maximum(q, 0.0), axis=0)
    assert q.shape[1:] == (H, CELLS) and np.isfinite(q).all()
    return q


def run_standard_family(family, weights_path):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    plan = json.loads((ROOT / 'plan.json').read_text())
    if family == 'timestral':
        from timestral import TimestralForecaster
        model = TimestralForecaster.from_pretrained(weights_path, device='cuda', local_files_only=True)
        transforms = ('raw', 'log', 'asinh')
    elif family in ('t0gamma', 't0beta'):
        from t0 import T0Forecaster
        model = T0Forecaster.from_pretrained(weights_path, local_files_only=True, token=False).cuda().eval()
        transforms = ('raw', 'log', 'asinh')
    elif family == 'timesfm':
        from timesfm3 import ModelConfig, TimesFM3Evaluator
        model = TimesFM3Evaluator(ModelConfig(checkpoint_path=weights_path, per_core_batch_size=4, device='cuda'))
        transforms = ('raw', 'log', 'asinh')
    elif family == 'chronos':
        from chronos import Chronos2Pipeline
        model = Chronos2Pipeline.from_pretrained(weights_path, local_files_only=True, device_map='cuda')
        transforms = ('raw', 'log')
    else:
        raise ValueError(family)

    # Run both weekday-only holdout origins (576, 865, 1440) and forward prefixes (336..1728):
    wk_df = pd.read_csv(ROOT / 'weekday_inference_input.csv')
    assert sha_file(ROOT / 'weekday_inference_input.csv') == plan['sunday_holdout']['weekday_inference_sha256']
    wk_values = wk_df.iloc[:, 1:].to_numpy(float)

    tasks = [('wk', o, wk_values[:o], plan['sunday_holdout']['weekday_inference_sha256'], pd.Timestamp('2024-12-02 00:00:00')) for o in WK_ORIGINS]
    for item in plan['forward_prefixes']:
        o = item['origin']
        p_path = ROOT / f'prefix_{o}.csv'
        assert sha_file(p_path) == item['sha256']
        df_o = pd.read_csv(p_path)
        tasks.append(('fwd', o, df_o.iloc[:, 1:].to_numpy(float), item['sha256'], pd.to_datetime(df_o.iloc[0, 0])))

    for tag, o, val_prefix, expected_sha, t0_stamp in tasks:
        if tag == 'wk':
            phase = np.arange(o + H) * 2.0 * np.pi / 288.0
            dates = pd.date_range(t0_stamp, periods=o + H, freq='5min')
        else:
            dates = pd.date_range(t0_stamp, periods=o + H, freq='5min')
            phase = np.asarray(dates.hour * 60 + dates.minute) * 2.0 * np.pi / 1440.0
        clock = np.stack([np.sin(phase), np.cos(phase)]).astype('float32')

        for tr in transforms:
            out_dir = ROOT / f'foundation/{tag}/{family}/{tr}/{o}'
            if (out_dir / 'complete.json').exists():
                continue
            tick = time.perf_counter()
            x, scale = transform_series(val_prefix, tr)
            with torch.inference_mode():
                if family == 'timestral':
                    res = model.forecast(x.T[None], prediction_length=H, known_covariates=clock[None])
                    raw_q = res.quantiles.detach().float().cpu().numpy().reshape(CELLS, H, -1).transpose(2, 1, 0)
                    levels = np.asarray(res.quantile_levels, float)
                elif family in ('t0gamma', 't0beta'):
                    levels = np.array([0.01, *[i / 20 for i in range(1, 20)], 0.99])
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
                elif family == 'timesfm':
                    levels = np.arange(1, 10) / 10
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
                elif family == 'chronos':
                    levels = np.arange(1, 10) / 10
                    frames, future = [], []
                    for c_idx in range(CELLS):
                        frames.append(pd.DataFrame(dict(
                            id=str(c_idx), timestamp=dates[:o], target=x[:, c_idx],
                            sin_tod=clock[0, :o], cos_tod=clock[1, :o],
                        )))
                        future.append(pd.DataFrame(dict(
                            id=str(c_idx), timestamp=dates[o:],
                            sin_tod=clock[0, o:], cos_tod=clock[1, o:],
                        )))
                    res = model.predict_df(
                        pd.concat(frames), future_df=pd.concat(future),
                        prediction_length=H, quantile_levels=levels.tolist(),
                        id_column='id', timestamp_column='timestamp', target='target',
                        context_length=2048, batch_size=96, cross_learning=False,
                    )
                    raw_q = np.stack([
                        res.pivot(index='timestamp', columns='id', values=str(lv) if str(lv) in res else lv)
                        .reindex(index=dates[o:], columns=[str(c_idx) for c_idx in range(CELLS)]).to_numpy()
                        for lv in levels
                    ])
            q = invert_series(raw_q, tr, scale)
            out_dir.mkdir(parents=True, exist_ok=True)
            np.save(out_dir / 'quantiles.npy', q)
            write(out_dir / 'complete.json', dict(
                tag=tag, family=family, transform=tr, origin=o,
                levels=levels.tolist(), seconds=time.perf_counter() - tick,
                input_sha256=expected_sha, max_observation=o - 1,
            ))
            print('GRID273_OK', tag, family, tr, o, round(time.perf_counter() - tick, 2), flush=True)


def run_toto_family(model_tag, weights_path):
    from toto2 import Toto2Model
    torch.set_num_threads(4)
    torch.manual_seed(42)
    plan = json.loads((ROOT / 'plan.json').read_text())
    model = Toto2Model.from_pretrained(Path(weights_path), local_files_only=True, token=False).to('cuda').eval()
    levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    wk_df = pd.read_csv(ROOT / 'weekday_inference_input.csv')
    wk_values = wk_df.iloc[:, 1:].to_numpy(float)
    tasks = [('wk', o, wk_values[:o], plan['sunday_holdout']['weekday_inference_sha256']) for o in WK_ORIGINS]
    for item in plan['forward_prefixes']:
        o = item['origin']
        df_o = pd.read_csv(ROOT / f'prefix_{o}.csv')
        tasks.append(('fwd', o, df_o.iloc[:, 1:].to_numpy(float), item['sha256']))

    for tag, o, val_prefix, expected_sha in tasks:
        usable = (len(val_prefix) // 32) * 32
        sub = val_prefix[len(val_prefix) - usable:].copy()
        for tr in ('raw', 'asinh', 'log'):
            for group in ('joint', 'uni'):
                if model_tag == 'toto22m' and group == 'uni':
                    continue
                out_dir = ROOT / f'foundation/{tag}/{model_tag}/{tr}_{group}/{o}'
                if (out_dir / 'complete.json').exists():
                    continue
                tick = time.perf_counter()
                x, scale = transform_series(sub, tr)
                parts = []
                with torch.inference_mode():
                    if group == 'joint':
                        batches = [torch.as_tensor(x.T[None], device='cuda')]
                    else:
                        batches = [torch.as_tensor(x.T[j:j + 32, None], device='cuda') for j in range(0, CELLS, 32)]
                    for target in batches:
                        pred = model.forecast(
                            dict(
                                target=target,
                                target_mask=torch.ones_like(target, dtype=torch.bool),
                                series_ids=torch.zeros(target.shape[:2], dtype=torch.long, device='cuda'),
                            ),
                            horizon=H,
                            decode_block_size=None,
                            has_missing_values=False,
                        )
                        a = pred.float().cpu().numpy()
                        parts.append(a.transpose(1, 2, 0, 3).reshape(-1, 9, H))
                raw_q = np.concatenate(parts, axis=0).astype(float).transpose(1, 2, 0)
                q = invert_series(raw_q, tr, scale)
                out_dir.mkdir(parents=True, exist_ok=True)
                np.save(out_dir / 'quantiles.npy', q)
                write(out_dir / 'complete.json', dict(
                    tag=tag, family=model_tag, transform=f'{tr}_{group}', origin=o,
                    levels=levels, seconds=time.perf_counter() - tick,
                    input_sha256=expected_sha, max_observation=o - 1,
                ))
                print('GRID273_TOTO_OK', tag, model_tag, f'{tr}_{group}', o, round(time.perf_counter() - tick, 2), flush=True)


if __name__ == '__main__':
    kind = sys.argv[1]
    fam = sys.argv[2]
    w_path = sys.argv[3]
    if kind == 'standard':
        run_standard_family(fam, w_path)
    elif kind == 'toto':
        run_toto_family(fam, w_path)
