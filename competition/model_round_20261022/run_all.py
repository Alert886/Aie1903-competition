"""Run fusion-first tracks, then Timer/TabPFN; write round conclusion."""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import round_common as rc
import fuse_gated
import block_mean
import metric_residual
import cell_clusters
import tabpfn_retry
import zeroshot_timer

ROOT = Path(__file__).resolve().parent


def _top(summary, n=5):
    return sorted(summary or [], key=lambda r: -r.get("mean_gain_percent", -999))[:n]


def main():
    t0 = time.perf_counter()
    results = {}
    (ROOT / "runs").mkdir(parents=True, exist_ok=True)
    rc.write(ROOT / "runs/status_at_start.json", {**rc.status_snapshot(), "cuda_check": _cuda()})

    for key, fn in [
        ("gated", fuse_gated.run),
        ("block_mean", block_mean.run),
        ("metric_residual", metric_residual.run),
        ("clusters", cell_clusters.run),
        ("tabpfn", tabpfn_retry.run),
    ]:
        try:
            print("TRACK_START", key, flush=True)
            fn()
            results[key] = "ok"
        except Exception as exc:
            results[key] = f"fail: {exc}"
            rc.write(ROOT / f"runs/{key}/error.json", {"error": str(exc), "trace": traceback.format_exc()})
            print("TRACK_FAIL", key, exc, flush=True)

    try:
        print("TRACK_START timer", flush=True)
        # Full 217 cells on GPU; may take long — checkpoints every 5 cells
        zeroshot_timer.run(device="cuda", max_cells=None)
        results["timer"] = "ok"
    except Exception as exc:
        results["timer"] = f"fail: {exc}"
        rc.write(ROOT / "runs/timer/error.json", {"error": str(exc), "trace": traceback.format_exc()})
        print("TRACK_FAIL timer", exc, flush=True)

    conclusion = {
        "updated_unix": time.time(),
        "seconds": time.perf_counter() - t0,
        "default_csv_unchanged": True,
        "default_candidate": "temporal_round_20261018/runs/joint_final/distribution_balanced_exclude_none/candidate_official.csv",
        "results": results,
        "tracks": {},
        "any_upgrade": False,
        "cuda": _cuda(),
    }
    for track in ["gated", "block_mean", "metric_residual", "clusters", "tabpfn", "timer"]:
        fp = ROOT / f"runs/{track}/fuse_dev.json"
        sk = ROOT / f"runs/{track}/skip.json"
        entry = {}
        if sk.exists():
            entry["skip"] = rc.read(sk)
        if fp.exists():
            f = rc.read(fp)
            entry["frozen_candidate"] = f.get("frozen_candidate")
            entry["top"] = _top(f.get("summary", []))
            if f.get("frozen_candidate"):
                conclusion["any_upgrade"] = True
                conclusion["default_csv_unchanged"] = False
        # extra skips
        for extra in (ROOT / f"runs/{track}/skip_tabpfn.json", ROOT / f"runs/{track}/error.json"):
            if extra.exists():
                entry[extra.stem] = rc.read(extra)
        conclusion["tracks"][track] = entry

    rc.write(ROOT / "runs/round_conclusion.json", conclusion)
    print("PIPELINE_DONE", json.dumps(results), "upgrade", conclusion["any_upgrade"], flush=True)


def _cuda():
    try:
        import torch

        return {
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except Exception as exc:
        return {"error": str(exc)}


if __name__ == "__main__":
    main()
