"""Replay the restored fixed reference; this entry never fits or scores a model."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
sys.path.insert(0, str(ROOT))
import evaluation as ev
sys.path.insert(0, str(P / "calibration_loadshape_20261018"))
import verify as original


def replay(origin):
    registration = ev.verify_baseline()
    for name, digest in registration["files"].items():
        assert ev.sha(P / name) == digest, name
    original.m.guard()
    confirmation = json.loads((P / "calibration_loadshape_20261018/confirmation.json").read_text(encoding="utf-8"))
    row = next(x for x in confirmation["rows"] if x["name"] == ev.BASE.name)
    pred = original.replay(origin, row["recipe"])
    expected = ev.load(ev.BASE / f"{origin}.npy")
    difference = float(np.max(np.abs(pred-expected)))
    np.testing.assert_allclose(pred, expected, rtol=0, atol=1e-7)
    return pred, difference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--origin", type=int, choices=ev.ALL+[1728], default=1728)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        differences = {str(o): replay(o)[1] for o in ev.ALL+[1728]}
        print(json.dumps(dict(passed=True, max_abs_by_origin=differences,
                             exact=all(v == 0 for v in differences.values()),
                             absolute_tolerance=1e-7, scores_read=False), indent=2))
        return
    if args.output is None or args.output.suffix.lower() not in {".npy", ".csv"}:
        parser.error("Supply a new .npy or .csv --output path, or use --verify-only.")
    assert not args.output.exists(), "Output exists; old results are never overwritten."
    pred, difference = replay(args.origin)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".npy":
        np.save(args.output, pred)
    else:
        data = ev.Data()
        frame = pd.DataFrame(pred, columns=data.columns)
        frame.insert(0, "timestamp", data.timestamps[args.origin:args.origin+289].strftime("%Y-%m-%d %H:%M:%S"))
        assert frame.shape == (289, 218)
        frame.to_csv(args.output, index=False, lineterminator="\n")
    print(json.dumps(dict(output=str(args.output.resolve()), sha256=ev.sha(args.output),
                          max_abs_from_original=difference, identical_csv_bytes_not_promised=True,
                          no_training=True, official_submission=False), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
