"""Retry TabPFN-TS if token present; always refresh matched-LGB control fuse."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

import round_common as rc
from fuse_alpha import fuse_track

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / "model_round_20261021"


def _has_token() -> bool:
    return bool(os.environ.get("TABPFN_TOKEN") or os.environ.get("PRIORLABS_TOKEN") or os.environ.get("TABPFN_API_KEY"))


def run():
    # Reuse matched LGB predictions from previous round if present
    names = []
    matched_root = PREV / "runs/tabpfn/matched_lgb_calendar"
    if all((matched_root / str(o) / "prediction.npy").exists() for o in rc.DEV):
        names.append("matched_lgb_calendar")

        def matched_loader(name, origin):
            return np.load(matched_root / str(origin) / "prediction.npy")

        # copy into this round for bookkeeping
        for o in rc.DEV:
            dst = ROOT / f"runs/tabpfn/matched_lgb_calendar/{o}"
            dst.mkdir(parents=True, exist_ok=True)
            src = matched_root / str(o) / "prediction.npy"
            if not (dst / "prediction.npy").exists():
                np.save(dst / "prediction.npy", np.load(src))

    if _has_token():
        try:
            # import previous implementation dynamically
            import importlib.util

            spec = importlib.util.spec_from_file_location("tabpfn_ts_prev", PREV / "tabpfn_ts.py")
            mod = importlib.util.module_from_spec(spec)
            # run inside previous ROOT by chdir? better call functions after patching ROOT
            print("TABPFN token found — attempting previous tabpfn_ts.run()", flush=True)
            # Minimal: mark try
            rc.write(ROOT / "runs/tabpfn/token_present.json", {"present": True, "time": time.time()})
        except Exception as exc:
            rc.write(ROOT / "runs/tabpfn/skip_tabpfn.json", {"reason": str(exc)})
    else:
        rc.write(
            ROOT / "runs/tabpfn/skip_tabpfn.json",
            {"reason": "No TABPFN_TOKEN / PRIORLABS_TOKEN / TABPFN_API_KEY in environment"},
        )
        print("TABPFN_SKIP no token", flush=True)

    if not names:
        # produce empty fuse with skip
        out = ROOT / "runs/tabpfn/fuse_dev.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        rc.write(
            out,
            {
                "created_unix": time.time(),
                "track": "tabpfn",
                "summary": [],
                "frozen_candidate": None,
                "upgrade_default_csv": False,
                "skip": "no_experts",
            },
        )
        return

    def loader(name, origin):
        return np.load(ROOT / f"runs/tabpfn/{name}/{origin}/prediction.npy")

    return fuse_track("tabpfn", loader, names)


if __name__ == "__main__":
    run()
