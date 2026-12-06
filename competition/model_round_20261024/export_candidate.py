"""Export frozen matched-residual candidate (does not overwrite recommended CSV)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import matched_residual_fuse as fuse
import round_common as rc

ROOT = Path(__file__).resolve().parent


def main():
    frozen_path = ROOT / "runs/matched_residual/frozen.json"
    assert frozen_path.exists()
    frozen = rc.read(frozen_path)["selected"][0]
    out_dir = ROOT / "runs/final" / frozen["name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    for o in sorted(set(rc.ALL_SIX + [1728])):
        pred = fuse.predict(
            o, frozen["expert"], frozen["gate"], frozen["space"], frozen["alpha"], frozen["cal"]
        )
        np.save(out_dir / f"{o}.npy", pred)
        print("SAVE", o, flush=True)

    base = pd.read_csv(rc.MATCHED_CSV)
    cols = [f"Cell_{i:03d}" for i in range(1, 218)]
    pred1728 = np.load(out_dir / "1728.npy")
    out = base.copy()
    out[cols] = pred1728
    csv_path = out_dir / "candidate_official.csv"
    out.to_csv(csv_path, index=False)

    meta = {
        "name": frozen["name"],
        "base": "matched_mean_exclude_M6",
        "matched_sha256": rc.MATCHED_SHA256,
        "does_not_overwrite_recommended": True,
        "expert": frozen["expert"],
        "gate": frozen["gate"],
        "space": frozen["space"],
        "alpha": frozen["alpha"],
        "cal": frozen["cal"],
        "dev": frozen["dev"],
        "confirm": frozen["confirm"],
        "all_six": frozen["all_six"],
        "triple_pass": frozen["triple_pass"],
        "candidate_official_csv": str(csv_path.relative_to(ROOT)),
        "candidate_sha256": rc.sha(csv_path),
    }
    rc.write(out_dir / "meta.json", meta)
    print("CSV", csv_path, "sha", meta["candidate_sha256"], flush=True)
    return meta


if __name__ == "__main__":
    main()
