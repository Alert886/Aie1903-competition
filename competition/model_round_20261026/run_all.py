"""Train TimeXer, TFT, MOMENT, and local TabPFN-TS, then fuse against matched_mean."""
from __future__ import annotations

import argparse
import time
import traceback

import round_common as rc
import train_moment
import train_scratch
import train_tabpfn
from fuse_compare import run as fuse_run

PROTOCOL = {
    "created_for": "model_round_20261026",
    "scratch_models": ["timexer", "tft"],
    "foundation_models": ["AutonLab/MOMENT-1-small", "tabpfn-time-series LOCAL"],
    "moment_modes": ["moment_zeroshot", "moment_head"],
    "updates": train_scratch.UPDATES,
    "moment_steps": train_moment.STEPS,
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    rc.ROOT.joinpath("runs").mkdir(parents=True, exist_ok=True)
    protocol_path = rc.ROOT / "protocol.json"
    if not protocol_path.exists():
        rc.write(protocol_path, {**PROTOCOL, "created_unix": time.time(), "matched_sha256": rc.verify_matched_csv()})
    if args.smoke:
        train_scratch.train_one("timexer", 720, updates=2)
        print("SMOKE_OK", flush=True)
        return
    t0 = time.perf_counter()
    errors = {}
    for stage, fn in (
        ("scratch", train_scratch.run),
        ("moment", train_moment.run),
        ("tabpfn", train_tabpfn.run),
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
