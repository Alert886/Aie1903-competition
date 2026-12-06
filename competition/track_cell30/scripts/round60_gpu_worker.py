"""Round 60 GPU worker: generate representation-transformed foundation quantiles & peer-graph neural specialists."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import sys, json, time, hashlib, copy, inspect, textwrap, dataclasses
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path('/root/aie1903_round60')
R48 = Path('/root/aie1903_round48')
R27 = Path('/root/aie1903_round27/portal_routes_20261031')
ORIGINS = (336, 625, 861, 1150, 1439)
H = 289
CELLS = 30

sys.path.insert(0, str(R27))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seasonal_anchor(prefix, origin):
    v = np.asarray(prefix[:origin], float)
    out = np.empty((H, CELLS), float)
    for h in range(H):
        idx = np.arange((origin + h) % 288, origin, 288)
        assert len(idx) > 0 and idx.max() < origin
        out[h] = v[idx].mean(0)
    return out


def prepare_variant_input(prefix, origin, variant):
    v = np.asarray(prefix[:origin], float).copy()
    assert v.shape == (origin, CELLS) and np.isfinite(v).all()
    scale = np.maximum(v.mean(0), 1.0)
    meta = {'scale': scale, 'variant': variant}
    if variant == 'asinh':
        x = np.arcsinh(v / scale)
    elif variant == 'totalshare':
        total = v.sum(1, keepdims=True)
        shares = v / np.maximum(total, 1.0)
        x = np.concatenate([total, shares], axis=1)
    elif variant == 'seasonaldiff':
        assert origin > 288
        x = v[288:origin] - v[:origin - 288]
        meta['anchor'] = seasonal_anchor(v, origin)
    elif variant == 'downsample3':
        k = 3
        usable = (origin // k) * k
        x = v[origin - usable:origin].reshape(-1, k, CELLS).mean(1)
        meta['factor'] = k
    else:
        raise ValueError(variant)
    return x.astype(np.float32), meta


def invert_variant_output(raw_q, meta):
    variant = meta['variant']
    q = np.asarray(raw_q, float)
    if variant == 'downsample3':
        k = meta['factor']
        h_ds = q.shape[1]
        xp = np.arange(h_ds) * k + (k - 1) / 2.0
        expanded = np.empty((q.shape[0], H, q.shape[2]), float)
        for qi in range(q.shape[0]):
            for j in range(q.shape[2]):
                expanded[qi, :, j] = np.interp(np.arange(H), xp, q[qi, :, j])
        q = expanded
    if variant == 'asinh':
        q = np.sinh(q) * meta['scale'][None, None, :]
    elif variant == 'totalshare':
        tot = np.maximum(q[:, :, :1], 0.0)
        sh = np.maximum(q[:, :, 1:], 0.0)
        sh = sh / np.maximum(sh.sum(-1, keepdims=True), 1e-12)
        q = tot * sh
    elif variant == 'seasonaldiff':
        q = q + meta['anchor'][None, :, :]
    q = np.sort(np.maximum(q, 0.0), axis=0)
    assert q.shape[1:] == (H, CELLS) and np.isfinite(q).all()
    return q


def run_foundation_family(family, weights_path):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    plan = json.loads((R48 / 'plan.json').read_text())
    if family == 'timesfm':
        from timesfm3 import ModelConfig, TimesFM3Evaluator
        model = TimesFM3Evaluator(ModelConfig(checkpoint_path=weights_path, per_core_batch_size=4, device='cuda'))
        variants = ('asinh', 'totalshare', 'seasonaldiff', 'downsample3')
        levels = np.arange(1, 10) / 10
    elif family == 'chronos':
        from chronos import Chronos2Pipeline
        model = Chronos2Pipeline.from_pretrained(weights_path, local_files_only=True, device_map='cuda')
        variants = ('asinh', 'totalshare', 'downsample3')
        levels = np.arange(1, 10) / 10
    elif family == 't0gamma':
        from t0 import T0Forecaster
        model = T0Forecaster.from_pretrained(weights_path, local_files_only=True, token=False).cuda().eval()
        variants = ('asinh', 'totalshare')
        levels = np.array([0.01, *[i / 20 for i in range(1, 20)], 0.99])
    elif family == 'timestral':
        from timestral import TimestralForecaster
        model = TimestralForecaster.from_pretrained(weights_path, device='cuda', local_files_only=True)
        variants = ('asinh', 'totalshare')
        levels = None
    else:
        raise ValueError(family)

    for item in plan['origins']:
        o = item['origin']
        p_path = R48 / f'prefix_{o}.csv'
        assert sha_file(p_path) == item['sha256']
        table = pd.read_csv(p_path)
        values = table.iloc[:, 1:].to_numpy(float)
        t0_stamp = pd.to_datetime(table.iloc[0, 0])

        for variant in variants:
            out_dir = ROOT / f'foundation/{family}/{variant}/{o}'
            if (out_dir / 'complete.json').exists():
                continue
            tick = time.perf_counter()
            x, meta = prepare_variant_input(values, o, variant)
            # Verify future-mutation invariance:
            padded = np.vstack([values, np.full((H, CELLS), 1e12)])
            x_mut, _ = prepare_variant_input(padded[:o], o, variant)
            np.testing.assert_array_equal(x, x_mut)

            k = meta.get('factor', 1)
            h_pred = int(np.ceil(H / k))
            len_x, n_series = x.shape
            step = pd.Timedelta(minutes=5 * k)
            end_obs = t0_stamp + pd.Timedelta(minutes=5 * o)
            start_stamp = end_obs - step * len_x
            stamps = pd.date_range(start_stamp, periods=len_x + h_pred, freq=step)
            minutes = np.asarray(stamps.hour * 60 + stamps.minute)
            clock = np.stack([np.sin(2.0 * np.pi * minutes / 1440.0), np.cos(2.0 * np.pi * minutes / 1440.0)]).astype(np.float32)

            with torch.inference_mode():
                if family == 'timesfm':
                    res = list(model.predict_batch(
                        contexts=[x.T],
                        horizon=h_pred,
                        past_future_covariates=[clock.copy()],
                        return_quantiles=True,
                        use_symmetric_averaging=False,
                        make_positive=(variant != 'seasonaldiff'),
                        sort_quantiles=True,
                        use_znorm=False,
                        padding_mode='none',
                    ))[0]
                    raw_q = np.asarray(res.quantiles).transpose(2, 1, 0)
                    q_levels = levels
                elif family == 'chronos':
                    frames, future = [], []
                    for c_idx in range(n_series):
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
                        prediction_length=h_pred, quantile_levels=levels.tolist(),
                        id_column='id', timestamp_column='timestamp', target='target',
                        context_length=2048, batch_size=96, cross_learning=True,
                    )
                    raw_q = np.stack([
                        res.pivot(index='timestamp', columns='id', values=str(lv) if str(lv) in res else lv)
                        .reindex(index=stamps[len_x:], columns=[str(c_idx) for c_idx in range(n_series)]).to_numpy()
                        for lv in levels
                    ])
                    q_levels = levels
                elif family == 't0gamma':
                    res = model.predict(
                        torch.tensor(x.T[None], device='cuda'),
                        horizon=h_pred,
                        quantile_levels=levels.tolist(),
                        future_covariates=torch.tensor(clock[None], device='cuda'),
                        trim_leading_missing=True,
                        symmetric_averaging=True,
                        clip_nonnegative=True,
                        snap_integers=False,
                    )
                    raw_q = res.quantiles.detach().float().cpu().numpy().reshape(n_series, h_pred, -1).transpose(2, 1, 0)
                    q_levels = levels
                elif family == 'timestral':
                    res = model.forecast(x.T[None], prediction_length=h_pred, known_covariates=clock[None])
                    raw_q = res.quantiles.detach().float().cpu().numpy().reshape(n_series, h_pred, -1).transpose(2, 1, 0)
                    q_levels = np.asarray(res.quantile_levels, float)

            q = invert_variant_output(raw_q, meta)
            assert q.shape == (len(q_levels), H, CELLS)
            out_dir.mkdir(parents=True, exist_ok=True)
            np.save(out_dir / 'quantiles.npy', q)
            write(out_dir / 'complete.json', dict(
                family=family, variant=variant, origin=o, levels=q_levels.tolist(),
                seconds=time.perf_counter() - tick, input_sha256=item['sha256'], max_observation=o - 1,
            ))
            print('FOUNDATION_OK', family, variant, o, round(time.perf_counter() - tick, 2), flush=True)


def run_peer_neural():
    import scratch_core as core
    _INTERP = {}
    def linear289(x):
        key = (x.shape[-1], str(x.device), x.dtype)
        if key not in _INTERP:
            with torch.inference_mode(False), torch.no_grad():
                eye = torch.eye(x.shape[-1], dtype=x.dtype)[None]
                _INTERP[key] = torch.nn.functional.interpolate(eye, size=289, mode='linear', align_corners=True)[0].to(x.device)
        return x @ _INTERP[key]
    _scope = dict(vars(core), linear289=linear289)
    exec(textwrap.dedent(inspect.getsource(core.Model.forward)).replace(
        "F.interpolate(raw,size=289,mode='linear',align_corners=True)", 'linear289(raw)'
    ), _scope)
    det_forward = _scope['forward']

    class PeerModel(core.Model):
        def forward(self, b):
            return det_forward(self, b)

    class PrefixData:
        def __init__(self, csv_path):
            df = pd.read_csv(csv_path)
            self.columns = list(df.columns[1:])
            self.timestamps = pd.to_datetime(df.iloc[:, 0])
            self.values = df.iloc[:, 1:].to_numpy(dtype=np.float64)
            # Extend clock by H steps for future known time-of-day
            full_dates = pd.date_range(self.timestamps.iloc[0], periods=len(df) + H, freq='5min')
            minutes = np.asarray(full_dates.hour * 60 + full_dates.minute)
            self.clock = np.stack([np.sin(2.0 * np.pi * minutes / 1440.0), np.cos(2.0 * np.pi * minutes / 1440.0)], axis=-1).astype(np.float32)

    plan = json.loads((R48 / 'plan.json').read_text())
    for item in plan['origins']:
        o = item['origin']
        p_path = R48 / f'prefix_{o}.csv'
        assert sha_file(p_path) == item['sha256']
        d = PrefixData(p_path)
        assert d.values.shape == (o, CELLS)

        for spec_name, head_type, loss_mode in [
            ('peer_mae', 'point', 'mae'),
            ('peer_rmse', 'point', 'rmse'),
            ('peer_mq_dual', 'mq', 'dual'),
        ]:
            for seed in (42, 1903):
                out_dir = ROOT / f'neural/{spec_name}/s{seed}/{o}'
                if (out_dir / 'complete.json').exists():
                    continue
                tick = time.perf_counter()
                core.runtime(seed)
                torch.use_deterministic_algorithms(True)
                torch.backends.cuda.enable_flash_sdp(False)
                torch.backends.cuda.enable_mem_efficient_sdp(False)
                torch.backends.cuda.enable_cudnn_sdp(False)
                torch.backends.cuda.enable_math_sdp(True)

                cfg = core.Config(
                    cells=CELLS, name=spec_name, lookback=144 if o == 336 else 288,
                    width=64, patch=12, transform='log', seasonal='smooth',
                    quantile=0.50, head=head_type, peers=True, prior=0.75,
                    augment=0.0, multiscale=True, short_anchor=0.25,
                    metric_weight=2.0, lr=3e-4, windows=4, seed=seed, dropout=0.1,
                )
                bank = core.Bank(d, o, cfg, 'cuda')
                m = PeerModel(cfg).cuda()
                opt = torch.optim.AdamW(m.parameters(), lr=cfg.lr, weight_decay=0.01)
                n_orig = len(bank.origins) - 1
                assert n_orig >= 1
                ema = None
                steps = 400
                curves = []
                for step in range(1, steps + 1):
                    edges = np.linspace(0, n_orig, cfg.windows + 1).astype(int)
                    ids = torch.tensor([np.random.randint(l, max(l + 1, r)) for l, r in zip(edges[:-1], edges[1:])], device='cuda')
                    b = bank.batch(ids)
                    m.train()
                    opt.zero_grad(set_to_none=True)
                    out = m(b)
                    pred = torch.expm1(out['point'].clamp(0, 23))
                    w = b['weight'].expand_as(pred)
                    err = pred - b['y']
                    ae = err.abs()
                    mae_term = (ae * w).sum() / w.sum().clamp_min(1.0) / bank.scales['MAE']
                    rmse_term = torch.sqrt((err.square() * w).sum() / w.sum().clamp_min(1.0) + 1.0) / bank.scales['RMSE']
                    if loss_mode == 'mae':
                        loss_val = 0.75 * mae_term + 0.25 * rmse_term
                    elif loss_mode == 'rmse':
                        loss_val = 0.25 * mae_term + 0.75 * rmse_term
                    else:
                        q_err = (out['quantiles'] - b['target'][..., None]) / b['sd'][None, :, None, None]
                        q_lv = torch.tensor([0.2, 0.4, 0.5, 0.6, 0.8], device=q_err.device)
                        pin = (torch.maximum(-q_lv * q_err, (1.0 - q_lv) * q_err) * b['weight'][..., None]).sum() / (w.sum().clamp_min(1.0) * 5.0)
                        loss_val = 0.3 * pin + 0.35 * mae_term + 0.35 * rmse_term
                    loss_val.backward()
                    nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
                    opt.step()
                    if step >= 50:
                        if ema is None:
                            ema = copy.deepcopy(m.state_dict())
                        else:
                            with torch.no_grad():
                                for k_p, v_p in m.state_dict().items():
                                    ema[k_p].lerp_(v_p, 0.04)
                    if step % 100 == 0:
                        curves.append(dict(step=step, loss=float(loss_val.detach())))

                m.load_state_dict(ema)
                m.eval()
                with torch.inference_mode():
                    pred_np = torch.expm1(m(bank.batch(predict=True))['point'].clamp(0, 23)).squeeze(0).T.double().cpu().numpy()
                assert pred_np.shape == (H, CELLS) and np.isfinite(pred_np).all() and (pred_np >= 0).all()
                out_dir.mkdir(parents=True, exist_ok=True)
                np.save(out_dir / 'prediction.npy', pred_np)
                torch.save(dict(state_dict=m.state_dict(), config=dataclasses.asdict(cfg), origin=o, seed=seed), out_dir / 'model.pt')
                m2 = PeerModel(cfg).cuda()
                m2.load_state_dict(torch.load(out_dir / 'model.pt', weights_only=True)['state_dict'])
                m2.eval()
                with torch.inference_mode():
                    pred_check = torch.expm1(m2(bank.batch(predict=True))['point'].clamp(0, 23)).squeeze(0).T.double().cpu().numpy()
                np.testing.assert_array_equal(pred_np, pred_check)
                write(out_dir / 'complete.json', dict(
                    spec=spec_name, origin=o, seed=seed, steps=steps,
                    input_sha256=item['sha256'], reload_equal=True,
                    seconds=time.perf_counter() - tick, curves=curves,
                ))
                print('NEURAL_OK', spec_name, seed, o, round(time.perf_counter() - tick, 2), flush=True)
                del m, m2, bank, opt, ema
                torch.cuda.empty_cache()


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'foundation':
        run_foundation_family(sys.argv[2], sys.argv[3])
    elif mode == 'neural':
        run_peer_neural()
