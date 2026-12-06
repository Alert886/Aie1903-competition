"""Round 64 GPU worker: run prefix-only inference for Toto-2-1B, Toto-2-22M, and T0-beta on RTX 5090."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import sys, json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path('/root/aie1903_round64')
R48 = Path('/root/aie1903_round48')
ORIGINS = (336, 625, 861, 1150, 1439)
H = 289
CELLS = 30


def sha_file(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def prepare_toto_input(values, origin, transform):
    past = np.asarray(values[:origin], float).copy()
    assert past.shape == (origin, CELLS) and np.isfinite(past).all()
    scale = np.maximum(past.mean(0), 1.0)
    usable = (len(past) // 32) * 32
    assert usable >= 32
    x = past[len(past) - usable:].copy()
    if transform == 'asinh':
        x = np.arcsinh(x / scale)
    elif transform == 'log':
        x = np.log1p(x)
    return x.T.astype(np.float32), scale, int(usable)


def run_toto(model_tag):
    import torch
    from toto2 import Toto2Model
    torch.manual_seed(42)
    torch.set_num_threads(4)
    ckpt_dir = ROOT / f'models/{model_tag}'
    model = Toto2Model.from_pretrained(ckpt_dir, local_files_only=True, token=False).to('cuda').eval()
    plan = json.loads((R48 / 'plan.json').read_text())
    levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    for item in plan['origins']:
        o = item['origin']
        p_path = R48 / f'prefix_{o}.csv'
        assert sha_file(p_path) == item['sha256']
        table = pd.read_csv(p_path)
        values = table.iloc[:, 1:].to_numpy(float)

        for transform in ('raw', 'asinh', 'log'):
            for group in ('joint', 'uni'):
                out_dir = ROOT / f'foundation/{model_tag}/{transform}_{group}/{o}'
                if (out_dir / 'complete.json').exists():
                    continue
                tick = time.perf_counter()
                x, scale, usable = prepare_toto_input(values, o, transform)
                padded = np.vstack([values, np.full((H, CELLS), 1e12)])
                x_mut, s_mut, _ = prepare_toto_input(padded[:o], o, transform)
                np.testing.assert_array_equal(x, x_mut)
                np.testing.assert_array_equal(scale, s_mut)

                parts = []
                with torch.inference_mode():
                    if group == 'joint':
                        batches = [torch.as_tensor(x[None], device='cuda')]
                    else:
                        batches = [torch.as_tensor(x[j:j + 8, None], device='cuda') for j in range(0, CELLS, 8)]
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
                        assert a.shape == (9, target.shape[0], target.shape[1], H)
                        parts.append(a.transpose(1, 2, 0, 3).reshape(-1, 9, H))
                raw = np.concatenate(parts, axis=0).astype(np.float64)
                assert raw.shape == (CELLS, 9, H) and np.isfinite(raw).all()
                q = raw.transpose(1, 2, 0)
                if transform == 'asinh':
                    q = np.sinh(np.clip(q, -30.0, 30.0)) * scale[None, None, :]
                elif transform == 'log':
                    q = np.expm1(np.clip(q, -30.0, 23.0))
                q = np.sort(np.maximum(q, 0.0), axis=0)
                assert q.shape == (9, H, CELLS) and np.isfinite(q).all()

                out_dir.mkdir(parents=True, exist_ok=True)
                np.save(out_dir / 'quantiles.npy', q)
                write(out_dir / 'complete.json', dict(
                    model=model_tag, transform=transform, group=group,
                    origin=o, usable_context=usable, levels=levels,
                    seconds=time.perf_counter() - tick,
                    input_sha256=item['sha256'], max_observation=o - 1,
                ))
                print('TOTO_OK', model_tag, f'{transform}_{group}', o, round(time.perf_counter() - tick, 2), flush=True)


def run_t0beta():
    import torch
    from t0 import T0Forecaster
    torch.manual_seed(42)
    torch.set_num_threads(4)
    ckpt_dir = ROOT / 'models/t0beta'
    model = T0Forecaster.from_pretrained(str(ckpt_dir), local_files_only=True, token=False).cuda().eval()
    plan = json.loads((R48 / 'plan.json').read_text())
    levels = np.array([0.01, *[i / 20 for i in range(1, 20)], 0.99])

    for item in plan['origins']:
        o = item['origin']
        p_path = R48 / f'prefix_{o}.csv'
        assert sha_file(p_path) == item['sha256']
        table = pd.read_csv(p_path)
        values = table.iloc[:, 1:].to_numpy(float)
        dates = pd.date_range(pd.to_datetime(table.iloc[0, 0]), periods=o + H, freq='5min')
        phase = np.asarray(dates.hour * 60 + dates.minute) * 2.0 * np.pi / 1440.0
        clock = np.stack([np.sin(phase), np.cos(phase)]).astype('float32')

        for transform in ('raw', 'log', 'asinh'):
            out_dir = ROOT / f'foundation/t0beta/{transform}/{o}'
            if (out_dir / 'complete.json').exists():
                continue
            tick = time.perf_counter()
            v = values[:o].copy()
            scale = np.maximum(v.mean(0), 1.0)
            if transform == 'log':
                x = np.log1p(v).T.astype('float32')
            elif transform == 'asinh':
                x = np.arcsinh(v / scale).T.astype('float32')
            else:
                x = v.T.astype('float32')
            with torch.inference_mode():
                res = model.predict(
                    torch.tensor(x[None], device='cuda'),
                    horizon=H,
                    quantile_levels=levels.tolist(),
                    future_covariates=torch.tensor(clock[None], device='cuda'),
                    trim_leading_missing=True,
                    symmetric_averaging=True,
                    clip_nonnegative=True,
                    snap_integers=False,
                )
                q = res.quantiles.detach().float().cpu().numpy().reshape(CELLS, H, -1).transpose(2, 1, 0).astype(float)
            if transform == 'log':
                q = np.expm1(np.clip(q, -30.0, 23.0))
            elif transform == 'asinh':
                q = np.sinh(np.clip(q, -30.0, 30.0)) * scale[None, None, :]
            q = np.sort(np.maximum(q, 0.0), axis=0)
            assert q.shape == (len(levels), H, CELLS) and np.isfinite(q).all()
            out_dir.mkdir(parents=True, exist_ok=True)
            np.save(out_dir / 'quantiles.npy', q)
            write(out_dir / 'complete.json', dict(
                model='t0beta', transform=transform, origin=o,
                levels=levels.tolist(), seconds=time.perf_counter() - tick,
                input_sha256=item['sha256'], max_observation=o - 1,
            ))
            print('T0BETA_OK', transform, o, round(time.perf_counter() - tick, 2), flush=True)


if __name__ == '__main__':
    kind = sys.argv[1]
    if kind in ('toto1b', 'toto22m'):
        run_toto(kind)
    elif kind == 't0beta':
        run_t0beta()
