"""Run matched-base residual + learnable gate; write conclusion."""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import round_common as rc
import matched_residual_fuse
import learnable_gate

ROOT = Path(__file__).resolve().parent


def main():
    t0 = time.perf_counter()
    results = {}
    (ROOT / "runs").mkdir(parents=True, exist_ok=True)
    try:
        print("TRACK matched_residual", flush=True)
        matched_residual_fuse.run()
        results["matched_residual"] = "ok"
    except Exception as exc:
        results["matched_residual"] = f"fail: {exc}"
        rc.write(ROOT / "runs/matched_residual/error.json", {"error": str(exc), "trace": traceback.format_exc()})
        print("FAIL matched_residual", exc, flush=True)

    try:
        print("TRACK learnable_gate", flush=True)
        learnable_gate.run()
        results["learnable_gate"] = "ok"
    except Exception as exc:
        results["learnable_gate"] = f"fail: {exc}"
        rc.write(ROOT / "runs/learnable_gate/error.json", {"error": str(exc), "trace": traceback.format_exc()})
        print("FAIL learnable_gate", exc, flush=True)

    tracks = {}
    any_upgrade = False
    for track in ("matched_residual", "learnable_gate"):
        fp = ROOT / f"runs/{track}/fuse_dev.json"
        entry = {}
        if fp.exists():
            f = rc.read(fp)
            entry["frozen_candidate"] = f.get("frozen_candidate")
            entry["dev_selected_blind"] = f.get("dev_selected_blind")
            entry["upgrade_default_csv"] = f.get("upgrade_default_csv")
            entry["n_recipes"] = f.get("n_recipes") or f.get("n_dev_eligible")
            entry["top_dev"] = f.get("top_dev")
            if f.get("upgrade_default_csv"):
                any_upgrade = True
        err = ROOT / f"runs/{track}/error.json"
        if err.exists():
            entry["error"] = rc.read(err)
        tracks[track] = entry

    conclusion = {
        "updated_unix": time.time(),
        "seconds": time.perf_counter() - t0,
        "base": "matched_mean_exclude_M6",
        "matched_sha256": rc.verify_matched_csv(),
        "default_csv_unchanged": True,
        "upgrade_eligible": any_upgrade,
        "results": results,
        "tracks": tracks,
        "note": (
            "Fit hyperparameters on DEV only; CONFIRM is blind. "
            "Upgrade only if DEV-selected recipe also passes CONFIRM+ALL_SIX preferred gates vs matched."
        ),
        "status": rc.status_snapshot(),
    }
    rc.write(ROOT / "runs/round_conclusion.json", conclusion)
    print("PIPELINE_DONE", json.dumps(results), "upgrade", any_upgrade, flush=True)


if __name__ == "__main__":
    main()
