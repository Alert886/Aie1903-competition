"""Try PathFM, TimeBraid-2.5B, and MOMENT-1-large, then fuse whatever finished."""
from __future__ import annotations

import time
import traceback

import round_common as rc
import train_moment_large
import train_pathfm
import train_timebraid
from fuse_compare import run as fuse_run

PROTOCOL = {
    "created_for": "model_round_20261029",
    "foundation_models": [
        "PathFM-300M",
        train_timebraid.MODEL_ID,
        train_moment_large.MODEL_ID,
    ],
    "moment_modes": list(train_moment_large.MODES),
    "moment_steps": train_moment_large.STEPS,
    "timebraid_context": train_timebraid.CONTEXT,
    "timebraid_native": train_timebraid.NATIVE,
    "alphas": [0.02, 0.05, 0.08],
    "dev": rc.DEV,
    "confirm": rc.CONFIRM,
    "rule": "Choose fusion weights on DEV only. Replace the recommended CSV only after CONFIRM and ALL_SIX also pass.",
}


def _mark(stage, detail):
    path = rc.ROOT / "runs" / "progress.json"
    current = rc.read(path) if path.exists() else {"stages": []}
    current["stage"] = stage
    current["detail"] = detail
    current["updated_unix"] = time.time()
    current["stages"] = current.get("stages", []) + [{"stage": stage, "detail": detail, "unix": time.time()}]
    rc.write(path, current)
    print("PROGRESS", stage, detail, flush=True)


def main():
    rc.ROOT.joinpath("runs").mkdir(parents=True, exist_ok=True)
    protocol_path = rc.ROOT / "protocol.json"
    if not protocol_path.exists():
        rc.write(protocol_path, {**PROTOCOL, "created_unix": time.time(), "matched_sha256": rc.verify_matched_csv()})
    t0 = time.perf_counter()
    errors = {}
    for stage, fn in (
        ("pathfm", train_pathfm.run),
        ("timebraid", train_timebraid.run),
        ("moment", train_moment_large.run),
        ("fuse", fuse_run),
    ):
        try:
            _mark(stage, "start")
            fn()
            _mark(stage, "done")
        except Exception as exc:
            errors[stage] = str(exc)
            _mark(stage, f"fail {exc}")
            traceback.print_exc()
    rc.write(rc.ROOT / "runs" / "pipeline.json", {"seconds": time.perf_counter() - t0, "errors": errors})
    print("PIPELINE_DONE", errors or "ok", "sec", round(time.perf_counter() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
