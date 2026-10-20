"""Register and run the three REASSESSMENT tracks in order."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import round_common as rc
import catboost_trees as trees
import flowstate_infer as flow
import modern_tcn as tcn

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tracks",
        nargs="+",
        default=["trees"],
        choices=["trees", "flowstate", "modern_tcn", "all"],
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    tracks = ["trees", "flowstate", "modern_tcn"] if "all" in args.tracks else args.tracks
    start = time.perf_counter()
    status = rc.status_snapshot()
    rc.write(ROOT / "runs/status_at_start.json", status)
    print("STATUS", status, flush=True)

    if "trees" in tracks:
        if not (ROOT / "protocol_trees.json").exists():
            trees.register()
        trees.train_matrix()
        if (ROOT / "runs/trees/frozen.json").exists():
            trees.confirm_frozen()

    if "flowstate" in tracks:
        if not (ROOT / "protocol_flowstate.json").exists():
            flow.register()
        try:
            flow.run_dev(args.device)
        except SystemExit as exc:
            print("FLOWSTATE_SKIP", exc, flush=True)

    if "modern_tcn" in tracks:
        if not (ROOT / "protocol_modern_tcn.json").exists():
            tcn.register()
        try:
            tcn.run_dev(args.device)
        except SystemExit as exc:
            print("MODERN_TCN_SKIP", exc, flush=True)

    summary = {
        "seconds": time.perf_counter() - start,
        "status": rc.status_snapshot(),
        "trees_frozen": (ROOT / "runs/trees/frozen.json").exists(),
        "flowstate_frozen": (ROOT / "runs/flowstate/frozen.json").exists(),
        "modern_tcn_summary": (ROOT / "runs/modern_tcn/summary.json").exists(),
    }
    rc.write(ROOT / "runs/pipeline_summary.json", summary)
    print("PIPELINE_DONE", summary, flush=True)


if __name__ == "__main__":
    main()
