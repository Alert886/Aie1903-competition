"""Train the new scratch models and Chronos-Bolt, then fuse against matched_mean."""
from __future__ import annotations

import argparse
import time
import traceback

import round_common as rc
import train_foundation
import train_scratch
from fuse_compare import run as fuse_run

PROTOCOL = {
    "created_for": "model_round_20261025",
    "scratch_models": ["tide", "timemixer", "frets", "patchtst"],
    "foundation_models": ["amazon/chronos-bolt-small"],
    "foundation_modes": ["bolt_zeroshot", "bolt_head", "bolt_full"],
    "updates": train_scratch.UPDATES,
    "lookback": rc.LOOKBACK,
    "horizon": rc.HORIZON,
    "bolt_steps": {"head": train_foundation.HEAD_STEPS, "full": train_foundation.FULL_STEPS},
    "dev": rc.DEV,
    "confirm": rc.CONFIRM,
    "rule": "Choose fusion hyperparameters on DEV only. Replace the recommended CSV only if that recipe also passes CONFIRM and ALL_SIX.",
}


def _mark(stage: str, detail):
    path = rc.ROOT / "runs" / "progress.json"
    current = rc.read(path) if path.exists() else {"stages": []}
    current["stage"] = stage
    current["detail"] = detail
    current["updated_unix"] = time.time()
    current["stages"] = current.get("stages", []) + [{"stage": stage, "detail": detail, "unix": time.time()}]
    rc.write(path, current)
    print("PROGRESS", stage, detail, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    rc.ROOT.joinpath("runs").mkdir(parents=True, exist_ok=True)
    protocol_path = rc.ROOT / "protocol.json"
    if not protocol_path.exists():
        rc.write(protocol_path, {**PROTOCOL, "created_unix": time.time(), "matched_sha256": rc.verify_matched_csv()})
    if args.smoke:
        train_scratch.train_one("tide", 720, updates=2)
        print("SMOKE_OK", flush=True)
        return
    t0 = time.perf_counter()
    errors = {}
    try:
        _mark("scratch", "start")
        train_scratch.run()
        _mark("scratch", "done")
    except Exception as exc:
        errors["scratch"] = f"{exc}"
        _mark("scratch", f"fail {exc}")
        traceback.print_exc()
    try:
        _mark("foundation", "start")
        train_foundation.run()
        _mark("foundation", "done")
    except Exception as exc:
        errors["foundation"] = f"{exc}"
        _mark("foundation", f"fail {exc}")
        traceback.print_exc()
    try:
        _mark("fuse", "start")
        fuse_run()
        _mark("fuse", "done")
    except Exception as exc:
        errors["fuse"] = f"{exc}"
        _mark("fuse", f"fail {exc}")
        traceback.print_exc()
    rc.write(
        rc.ROOT / "runs" / "pipeline.json",
        {"seconds": time.perf_counter() - t0, "errors": errors},
    )
    print("PIPELINE_DONE", errors or "ok", "sec", round(time.perf_counter() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
