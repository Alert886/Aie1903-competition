"""Export frozen candidate predictions + official CSV under this round (does not overwrite G)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import log_softpeak_fuse as fuse
import round_common as rc

ROOT = Path(__file__).resolve().parent


def main():
    frozen_path = ROOT / "runs/log_softpeak/frozen.json"
    assert frozen_path.exists(), "run log_softpeak_fuse.py first"
    frozen = rc.read(frozen_path)["selected"][0]
    alpha = float(frozen["alpha"])
    cal = float(frozen["cal"])
    out_dir = ROOT / "runs/final" / frozen["name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "name": frozen["name"],
        "alpha": alpha,
        "cal": cal,
        "method": "log1p soft-peak × high-traffic seasonal blend onto G, then calibrate",
        "default_g": str(rc.G_DIR.relative_to(rc.HOME)),
        "does_not_overwrite_g": True,
        "dev": frozen["dev"],
        "confirm": frozen["confirm"],
        "all_six": frozen["all_six"],
    }
    origins = sorted(set(rc.ALL_SIX + [1728]))
    for o in origins:
        pred = fuse.predict(o, alpha, cal)
        np.save(out_dir / f"{o}.npy", pred)
        print("SAVE", o, pred.shape, flush=True)

    # official CSV at 1728
    g_csv = rc.G_CSV
    assert g_csv.exists()
    base = pd.read_csv(g_csv)
    cols = [f"Cell_{i:03d}" for i in range(1, 218)]
    pred1728 = np.load(out_dir / "1728.npy")
    assert pred1728.shape == (rc.HORIZON, 217)
    out = base.copy()
    out[cols] = pred1728
    csv_path = out_dir / "candidate_official.csv"
    out.to_csv(csv_path, index=False)
    meta["candidate_official_csv"] = str(csv_path.relative_to(ROOT))
    meta["candidate_sha256"] = rc.sha(csv_path)
    rc.write(out_dir / "meta.json", meta)
    print("CSV", csv_path, "sha", meta["candidate_sha256"], flush=True)
    return meta


if __name__ == "__main__":
    main()
