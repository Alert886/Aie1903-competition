"""Prepare synchronized Sunday holdouts and chronological forecasts for transfer."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INPUT = HERE / "inputs"
OUTPUT = HERE / "prepared_v3"
DAY = 288
ORIGINS = (861, 1150, 1439, 1728)
MATCH = np.array([176, 89, 157, 163, 60, 203, 140, 87, 207, 188, 158, 104, 80, 173, 154,
                  61, 205, 95, 49, 172, 18, 33, 174, 99, 132, 51, 103, 23, 40, 15])
SOURCES = {"cell30": ROOT / "portal_routes_20261031/data/cell30/cell_30_train.csv",
           "grid273": ROOT / "portal_routes_20261031/data/grid273/grid_train.csv",
           "aux187": INPUT / "cell_217_train.csv"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_data():
    frames = {name: pd.read_csv(path, index_col=0) for name, path in SOURCES.items()}
    dates = pd.to_datetime(frames["cell30"].index)
    assert len(dates) == 1728 and np.all(np.diff(dates.asi8) == 300 * 10**9)
    assert dates.equals(pd.to_datetime(frames["grid273"].index))
    aux_dates = pd.to_datetime(frames["aux187"].index)
    assert np.all(dates.asi8 - aux_dates.asi8 == 50 * 60 * 10**9)
    target = frames["cell30"].to_numpy(float)
    auxiliary = frames["aux187"].to_numpy(float)
    np.testing.assert_array_equal(target[:576], auxiliary[:576, MATCH])
    assert np.max(abs(target - auxiliary[:, MATCH])) <= 1.
    frames["aux187"] = frames["aux187"].drop(columns=frames["aux187"].columns[MATCH])
    assert frames["aux187"].shape == (1728, 187)
    frames["aux187"].index = frames["cell30"].index
    values = {name: frame.to_numpy(float) for name, frame in frames.items()}
    assert all(np.isfinite(y).all() and (y >= 0).all() for y in values.values())
    return dates, frames, values


def blocks(values, dates, cutoff):
    vals = values[:cutoff]
    ds = dates[:cutoff]
    pieces, visibility = [], []
    for day in ds.normalize().unique():
        if day.dayofweek == 5:
            continue
        active = ds.normalize() == day
        slots = (ds[active].hour * 60 + ds[active].minute) // 5
        p = np.zeros((DAY, vals.shape[1]))
        m = np.zeros(DAY, dtype=bool)
        p[slots] = vals[active]
        m[slots] = True
        pieces.append(p)
        visibility.append(m)
    return np.array(pieces), np.array(visibility)


def smooth(values, visible, sigma=2.):
    # Unobserved labels are replaced before any statistic or smoother is evaluated.
    safe = np.where(visible[..., None], values, 0.)
    numerator = gaussian_filter1d(safe, sigma=sigma, axis=0, mode="wrap")
    denominator = gaussian_filter1d(visible.astype(float), sigma=sigma, axis=0, mode="wrap")
    return numerator / np.maximum(denominator[..., None], .01)


def design(day_values, visible, domain, target_day, query_slots, weekend):
    n = day_values.shape[-1]
    day_ids = [i for i in range(1, len(day_values)) if i != target_day]
    if not day_ids:
        raise ValueError("At least one separate weekday is required")
    stack = np.stack([smooth(day_values[i], visible[i]) for i in day_ids])
    quality = np.stack([gaussian_filter1d(visible[i].astype(float), sigma=2., mode="wrap") for i in day_ids])
    quality = quality[..., None]
    mass = np.maximum(quality.sum(axis=0), .01)
    whole = (stack * quality).sum(axis=0) / mass
    geometric = np.expm1((np.log1p(stack) * quality).sum(axis=0) / mass)
    spread = np.sqrt(((stack - whole) ** 2 * quality).sum(axis=0) / mass)
    med = np.nanmedian(np.where(quality > .15, stack, np.nan), axis=0)
    scale = np.maximum(whole.mean(axis=0), 100.)
    minimum = 300. if domain == "grid273" else 2e4
    ref = np.maximum(.65 * whole + .35 * med, minimum)
    raw_ref = np.maximum(ref, 1.)
    anchor = []
    anchor_mean = []
    for group in range(6):
        hold = (np.arange(DAY) // 48 == group)
        hold = np.convolve(np.r_[hold[-12:], hold, hold[:12]].astype(int), np.ones(25, int), mode="same")[12:-12] > 0
        allow = visible[0] & ~hold
        assert not np.any(allow & (np.arange(DAY) // 48 == group))
        if allow.sum() < 12:
            anchor.append(np.ones(n))
            anchor_mean.append(np.ones(n))
            continue
        ratio = np.log1p(day_values[0, allow]) - np.log1p(raw_ref[allow])
        # Strong shrinkage guards series with only a small visible fraction of Sunday.
        ratio = np.median(ratio, axis=0)
        strength = allow.sum() / (allow.sum() + 96.)
        anchor.append(np.exp(strength * np.clip(ratio, -1.2, 1.2)))
        anchor_mean.append(np.clip((day_values[0, allow].mean(axis=0) + minimum) /
                                   (raw_ref[allow].mean(axis=0) + minimum), .4, 2.5))
    anchor, anchor_mean = np.asarray(anchor), np.asarray(anchor_mean)
    q = np.asarray(query_slots)
    phi = 2 * np.pi * q[:, None] / DAY
    label = np.broadcast_to(np.asarray(weekend, dtype=float).reshape(-1, 1), (len(q), n))
    phase = q // 48
    recent = np.where(quality[-1] > .15, stack[-1], whole)
    low_probability = ((stack < minimum) * quality).sum(axis=0) / mass
    fields = [np.log1p(ref[q]) / 15., np.broadcast_to(np.log1p(scale)[None] / 15., (len(q), n)),
              geometric[q] / ref[q], med[q] / ref[q], spread[q] / ref[q],
              recent[q] / ref[q], (whole[q] - recent[q]) / ref[q], low_probability[q], label,
              anchor[phase], anchor_mean[phase], np.median(anchor[phase], axis=1)[:, None],
              *(function(k * phi) for k in (1, 2, 3, 4) for function in (np.sin, np.cos)),
              *[np.full((len(q), n), domain == d) for d in ("cell30", "grid273", "aux187")]]
    x = np.stack([np.broadcast_to(f, (len(q), n)) for f in fields], axis=-1).astype(np.float32)
    return x, ref[q], med[q], anchor[phase]


def prepare_case(name, cutoff, heldout=None):
    dates, frames, raw = raw_data()
    packed = {}
    reserve = (192, 288) if name != "1728" else None
    meta = {"cutoff": cutoff, "heldout_sunday_slots": heldout, "global_reserved_sunday_slots": reserve,
            "embargo_slots": 12, "source_sha256": sha(Path(__file__)), "domains": {}}
    for domain, values in raw.items():
        day, visible = blocks(values, dates, cutoff)
        ban = np.zeros(DAY, dtype=bool)
        for span in (reserve, heldout):
            if span is None:
                continue
            start, stop = span
            ban |= ((np.arange(DAY) - start + 12) % DAY) < (stop - start + 24)
        if np.any(ban):
            visible[0, ban] = False
            day[0, ban] = 0.
        x_train, ref_train, y_train, weights = [], [], [], []
        for d in range(len(day)):
            if d > 0 and len(day) <= 2:
                continue
            rows = np.flatnonzero(visible[d])
            if not len(rows):
                continue
            x, ref, _, _ = design(day, visible, domain, d, rows, d == 0)
            x_train.append(x.reshape(-1, x.shape[-1]))
            ref_train.append(ref.ravel())
            y_train.append(day[d, rows].ravel())
            weights.append(np.full(ref.size, (3. if d == 0 else 1.) / values.shape[1], np.float32))
        for field, items in (("x", x_train), ("ref", ref_train), ("y", y_train), ("weight", weights)):
            packed[f"{domain}_train_{field}"] = np.concatenate(items).astype(np.float32)
        if heldout is not None:
            q = np.arange(*heldout)
            y = values[2 + q]
            is_weekend = True
        else:
            q = (np.arange(289) + (cutoff - 2)) % DAY
            y = values[cutoff:cutoff + 289] if cutoff < len(values) else np.empty((0, values.shape[1]))
            future_dates = pd.date_range(dates[cutoff - 1] + pd.Timedelta(minutes=5), periods=289, freq="5min")
            is_weekend = future_dates.dayofweek >= 5
        x, ref, med, anchor = design(day, visible, domain, -1, q, is_weekend)
        packed[f"{domain}_future_x"] = x.astype(np.float32)
        packed[f"{domain}_future_ref"] = ref.astype(np.float32)
        packed[f"{domain}_future_y"] = y.astype(np.float64)
        packed[f"{domain}_future_median"] = med.astype(np.float32)
        packed[f"{domain}_future_anchor"] = anchor.astype(np.float32)
        meta["domains"][domain] = {"series": values.shape[1], "rows": len(packed[f"{domain}_train_y"]),
                                    "max_observation": str(dates[cutoff - 1]), "visible_sunday": int(visible[0].sum()),
                                    "raw_input_sha256": sha(SOURCES[domain])}
        if np.any(ban):
            altered = day.copy()
            altered[0, ban] = 1e12
            # The visibility mask must make even extreme held-out values irrelevant.
            after = design(altered, visible, domain, -1, q, is_weekend)
            before = design(day, visible, domain, -1, q, is_weekend)
            for check, expected in zip(after, before):
                np.testing.assert_array_equal(check, expected)
            for d in range(len(day)):
                rows = np.flatnonzero(visible[d])
                after = design(altered, visible, domain, d, rows, d == 0)
                before = design(day, visible, domain, d, rows, d == 0)
                for check, expected in zip(after, before):
                    np.testing.assert_array_equal(check, expected)
    file = OUTPUT / f"{name}.npz"
    np.savez_compressed(file, **packed)
    meta["prepared_sha256"] = sha(file)
    (OUTPUT / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(name, file.stat().st_size, {k: v["visible_sunday"] for k, v in meta["domains"].items()})


def main():
    OUTPUT.mkdir(exist_ok=True)
    for name, span in (("dev_early", (48, 96)), ("dev_midday", (120, 168)), ("holdout_night", (192, 288))):
        prepare_case(name, 1728, span)
    for origin in ORIGINS:
        prepare_case(str(origin), origin)


if __name__ == "__main__":
    main()
