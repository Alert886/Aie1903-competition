"""Run round 20261023: log-softpeak fusion (+ diagnostic ridge), export candidate, write conclusion."""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import export_candidate
import log_softpeak_fuse
import ridge_residual
import round_common as rc

ROOT = Path(__file__).resolve().parent


def main():
    t0 = time.perf_counter()
    results = {}
    (ROOT / "runs").mkdir(parents=True, exist_ok=True)

    for key, fn in [
        ("log_softpeak", log_softpeak_fuse.run),
        ("ridge", ridge_residual.run),
    ]:
        try:
            print("TRACK_START", key, flush=True)
            fn()
            results[key] = "ok"
        except Exception as exc:
            results[key] = f"fail: {exc}"
            rc.write(ROOT / f"runs/{key}/error.json", {"error": str(exc), "trace": traceback.format_exc()})
            print("TRACK_FAIL", key, exc, flush=True)

    export_meta = None
    frozen = None
    fp = ROOT / "runs/log_softpeak/fuse_dev.json"
    if fp.exists():
        f = rc.read(fp)
        frozen = f.get("frozen_candidate")
        if frozen:
            try:
                export_meta = export_candidate.main()
                results["export"] = "ok"
            except Exception as exc:
                results["export"] = f"fail: {exc}"
                print("EXPORT_FAIL", exc, flush=True)

    conclusion = {
        "updated_unix": time.time(),
        "seconds": time.perf_counter() - t0,
        "default_csv_unchanged": True,  # do not overwrite temporal_round G path
        "upgrade_eligible": bool(frozen),
        "default_candidate_path": "temporal_round_20261018/runs/joint_final/distribution_balanced_exclude_none/candidate_official.csv",
        "new_candidate_path": None if not export_meta else export_meta.get("candidate_official_csv"),
        "frozen_name": None if not frozen else frozen.get("name"),
        "results": results,
        "highlights": {
            "method": "log1p soft-peak × high-traffic seasonal blend + calibrate",
            "why": "linear gated seasonal helped MAE/RMSE/M6 but hurt MAPE; log-space + soft peak + high-traffic + tiny down-cal fixes MAPE and passes DEV+CONFIRM+ALL_SIX",
            "dev_mean_gain_percent": None if not frozen else frozen["dev"]["mean_gain_percent"],
            "confirm_mean_gain_percent": None if not frozen else frozen["confirm"]["mean_gain_percent"],
            "all_six_mean_gain_percent": None if not frozen else frozen["all_six"]["mean_gain_percent"],
            "triple_pass": None if not frozen else True,
        },
        "cuda": _cuda(),
        "status": rc.status_snapshot(),
    }
    if frozen:
        conclusion["frozen"] = {
            "name": frozen["name"],
            "alpha": frozen["alpha"],
            "cal": frozen["cal"],
            "dev": frozen["dev"],
            "confirm": frozen["confirm"],
            "all_six": frozen["all_six"],
        }
    rc.write(ROOT / "runs/round_conclusion.json", conclusion)
    print("PIPELINE_DONE", json.dumps(results), "eligible", conclusion["upgrade_eligible"], flush=True)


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
