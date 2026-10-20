"""Register and run all second-batch tracks."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import round_common as rc
import train_structures as structures
import zeroshot_kairos as kairos
import zeroshot_timer as timer
import tabpfn_ts as tabpfn

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--tracks",
        nargs="+",
        default=["structures", "kairos", "tabpfn", "timer"],
        choices=["structures", "kairos", "tabpfn", "timer", "all"],
    )
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    tracks = ["structures", "kairos", "tabpfn", "timer"] if "all" in a.tracks else a.tracks
    t0 = time.perf_counter()
    rc.write(ROOT / "runs/status_at_start.json", rc.status_snapshot())
    results = {}

    if "structures" in tracks:
        if not (ROOT / "protocol_structures.json").exists():
            structures.register()
        try:
            structures.run()
            results["structures"] = "ok"
        except Exception as exc:
            results["structures"] = f"fail: {exc}"
            print("STRUCTURES_FAIL", exc, flush=True)

    if "tabpfn" in tracks:
        if not (ROOT / "protocol_tabpfn.json").exists():
            tabpfn.register()
        try:
            tabpfn.run()
            results["tabpfn"] = "ok"
        except Exception as exc:
            results["tabpfn"] = f"fail: {exc}"
            print("TABPFN_FAIL", exc, flush=True)

    if "kairos" in tracks:
        if not (ROOT / "protocol_kairos.json").exists():
            kairos.register()
        try:
            kairos.run(a.device)
            results["kairos"] = "ok"
        except Exception as exc:
            results["kairos"] = f"fail: {exc}"
            print("KAIROS_FAIL", exc, flush=True)

    if "timer" in tracks:
        if not (ROOT / "protocol_timer.json").exists():
            timer.register()
        try:
            timer.run(a.device)
            results["timer"] = "ok"
        except Exception as exc:
            results["timer"] = f"fail: {exc}"
            print("TIMER_FAIL", exc, flush=True)

    summary = {"seconds": time.perf_counter() - t0, "results": results, "status": rc.status_snapshot()}
    # collect freezes
    freezes = {}
    for track in ["structures", "kairos", "tabpfn", "timer"]:
        fp = ROOT / "runs" / track / "fuse_dev.json"
        if fp.exists():
            freezes[track] = rc.read(fp).get("frozen_candidate")
    summary["frozen"] = freezes
    summary["any_upgrade"] = any(v is not None for v in freezes.values())
    rc.write(ROOT / "runs/round_conclusion.json", summary)
    print("PIPELINE_DONE", summary["results"], "upgrade", summary["any_upgrade"], flush=True)


if __name__ == "__main__":
    main()
