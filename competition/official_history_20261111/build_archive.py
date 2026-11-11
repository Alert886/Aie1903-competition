"""Validate portal rows and derive reusable official-score references."""

import csv
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path


HERE = Path(__file__).resolve().parent
METRICS = ("MAE", "RMSE", "MAPE", "masked_low", "masked_high")


def write(name, content):
    (HERE / name).write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def main():
    with (HERE / "official_submissions.csv").open(encoding="utf-8", newline="") as f:
        raw = list(csv.DictReader(f))
    assert len(raw) == len({r["submission_id"] for r in raw}) == 36
    assert Counter(r["track"] for r in raw) == {"cell30": 20, "grid273": 16}
    assert all(r["status"] == "Scored" and r["evaluator"] == "aie1903-pdf-1" for r in raw)
    assert all(Decimal(r[k]).is_finite() and Decimal(r[k]) >= 0 for r in raw for k in METRICS)
    rows = [{**r, **{k: float(r[k]) for k in METRICS}} for r in raw]
    masks = {"cell30": [300000, 1000000], "grid273": [10000, 100000]}
    source = {"retrieved_date": "2026-11-12", "timezone": "Asia/Shanghai", "team": "XMTech",
              "source_url": "http://10.20.30.29:8000/submissions", "source_method": "Authenticated visible portal DOM",
              "additional_source_url": "http://10.20.30.29:8000/submit",
              "scope": "Original 35-record full archive read on2026-11-11 plus Trial23 record4fa1484a read from authenticated Recent submissions on2026-11-12. Not a fresh full-history census.",
              "counts": dict(Counter(r["track"] for r in raw)), "mask_thresholds": masks}
    write("official_submissions.json", {**source, "records": rows})
    reference = {}
    for track in masks:
        track_rows = [r for r in rows if r["track"] == track]
        best = {}
        for k in METRICS:
            r = min(track_rows, key=lambda r: (r[k], r["submitted_at"]))
            value = next(v[k] for v in raw if v["submission_id"] == r["submission_id"])
            best[k] = {"value": r[k], "target_5pct_below": float(Decimal(value) * Decimal("0.95")),
                       "file": r["file"], "submission_id": r["submission_id"], "submitted_at": r["submitted_at"]}
        latest = max(track_rows, key=lambda r: r["submitted_at"])
        latest_raw = next(r for r in raw if r["submission_id"] == latest["submission_id"])
        reference[track] = {"best_per_metric": best, "latest": latest,
                            "target_5pct_below_latest": {k: float(Decimal(latest_raw[k]) * Decimal("0.95")) for k in METRICS}}
    write("official_references.json", {**source, "tracks": reference})
    prior = HERE.parent / "official_history_audit_20261103/portal_records.json"
    if prior.exists():
        old = json.loads(prior.read_text(encoding="utf-8"))["rows"]
        for track, date, file, ident, *metrics in old:
            now = next(r for r in rows if r["submission_id"] == ident)
            assert (now["track"], now["submitted_at"], now["file"]) == (track, date, file)
            assert [now[k] for k in METRICS] == metrics
    print(source["counts"])
    print({t: {k: v["target_5pct_below"] for k, v in ref["best_per_metric"].items()} for t, ref in reference.items()})


if __name__ == "__main__":
    main()
