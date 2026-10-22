"""Fuse PathFM, TimeBraid, and MOMENT-large onto matched_mean."""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

import round_common as rc

ALPHAS = [0.02, 0.05, 0.08]
CALS = [0.999, 0.9995, 1.0]
SPACES = ("linear", "log1p")
EXPERTS = ("pathfm", "timebraid", "moment_large_zeroshot", "moment_large_head")


def _expert_path(name: str, origin: int) -> Path:
    return rc.pred_path("foundation", name, origin)


def _available():
    return [name for name in EXPERTS if all(_expert_path(name, origin).exists() for origin in rc.TRAIN_ORIGINS)]


def soft_peak(hours):
    w = np.exp(-0.5 * ((hours - 10) / 2.5) ** 2) + np.exp(-0.5 * ((hours - 19) / 2.5) ** 2)
    return np.clip(w / np.maximum(w.max(), 1e-12), 0.0, 1.0)


def gate_none(origin, base):
    return np.ones(rc.HORIZON, dtype=np.float64)


def gate_soft_peak(origin, base):
    return soft_peak(rc.hour_of_horizon(origin))


def gate_soft_peak_high(origin, base):
    level = base.mean(axis=1)
    return soft_peak(rc.hour_of_horizon(origin)) * (level >= float(np.median(level)))


def gate_high(origin, base):
    level = base.mean(axis=1)
    return (level >= float(np.median(level))).astype(np.float64)


GATES = {
    "none": gate_none,
    "soft_peak": gate_soft_peak,
    "soft_peak_high": gate_soft_peak_high,
    "high": gate_high,
}


def blend(base, expert, alpha, gate, space):
    w = np.asarray(gate, dtype=np.float64).reshape(-1, 1)
    if space == "linear":
        return np.maximum(base + alpha * w * (expert - base), 0.0)
    mixed = np.log1p(base) + alpha * w * (np.log1p(np.maximum(expert, 0.0)) - np.log1p(base))
    return np.maximum(np.expm1(mixed), 0.0)


def _pair(name, origin, cache):
    key = (name, origin)
    if key not in cache:
        cache[key] = (rc.load_matched(origin), np.load(_expert_path(name, origin)).astype(np.float64))
    return cache[key]


def _predict(name, origin, gate, space, alpha, cal, cache):
    base, expert = _pair(name, origin, cache)
    return np.maximum(blend(base, expert, alpha, GATES[gate](origin, base), space) * cal, 0.0), base


def _eval(name, origins, gate, space, alpha, cal, cache):
    values = rc.dataset().values
    folds = []
    for origin in origins:
        pred, base = _predict(name, origin, gate, space, alpha, cal, cache)
        y = values[origin : origin + rc.HORIZON]
        folds.append({"origin": origin, **rc.report_vs_reference(y, pred, base)})
    return rc.aggregate(folds)


def _slim(agg):
    return {
        "mean_gain_percent": agg["mean_gain_percent"],
        "metric_gain_percent": agg["metric_gain_percent"],
        "metric_wins": agg["metric_wins"],
        "improved_folds": agg["improved_folds"],
        "preferred_four_mean": agg["preferred_four_mean"],
        "preferred_five_mean": agg["preferred_five_mean"],
        "folds": [
            {
                "origin": fold["origin"],
                "mean_gain_percent": fold["mean_gain_percent"],
                "improved_metrics": fold["improved_metrics"],
                "worst_ratio": fold["worst_ratio"],
                "metric_gain_percent": fold["metric_gain_percent"],
            }
            for fold in agg["folds"]
        ],
    }


def _export(name, gate, space, alpha, cal):
    out_dir = rc.ROOT / "runs" / "final" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    pred, _ = _predict(name, 1728, gate, space, alpha, cal, {})
    frame = pd.read_csv(rc.find_matched_dir() / "candidate_official.csv")
    frame[rc.cell_columns()] = pred
    csv_path = out_dir / "candidate_official.csv"
    frame.to_csv(csv_path, index=False)
    return csv_path


def _maybe_replace(winner, csv_path: Path):
    if not winner.get("triple_pass"):
        return {"replaced": False, "reason": "gates_not_passed"}
    backup = rc.OFFICIAL_CSV.with_name("candidate_official.before_20261029.csv")
    if not backup.exists():
        shutil.copy2(rc.OFFICIAL_CSV, backup)
    shutil.copy2(csv_path, rc.OFFICIAL_CSV)
    return {"replaced": True, "backup": str(backup), "new_sha256": rc.sha(rc.OFFICIAL_CSV), "name": winner["name"]}


def run():
    rc.verify_matched_csv()
    names = _available()
    if not names:
        payload = {
            "created_unix": time.time(),
            "base": "matched_mean_exclude_M6",
            "experts": [],
            "tracks": {},
            "winner": None,
            "exported_csv": None,
            "replacement": {"replaced": False, "reason": "no_complete_expert"},
        }
        rc.write(rc.ROOT / "runs" / "round_conclusion.json", payload)
        _notes(payload)
        print("FUSE_DONE", "winner", None, "replaced", False, flush=True)
        return payload
    cache = {}
    tracks = {}
    for name in names:
        print("FUSE", name, flush=True)
        summary = []
        for gate in GATES:
            for space in SPACES:
                for alpha in ALPHAS:
                    for cal in CALS:
                        dev = _slim(_eval(name, rc.DEV, gate, space, alpha, cal, cache))
                        summary.append(
                            {
                                "name": f"{name}__{gate}__{space}__a{alpha}__cal{cal}",
                                "expert": name,
                                "gate": gate,
                                "space": space,
                                "alpha": alpha,
                                "cal": cal,
                                "dev": dev,
                            }
                        )
        eligible = [row for row in summary if row["dev"]["preferred_four_mean"] or row["dev"]["preferred_five_mean"]]
        eligible.sort(key=lambda row: (-int(row["dev"]["preferred_five_mean"]), -row["dev"]["mean_gain_percent"]))
        selected = eligible[0] if eligible else max(summary, key=lambda row: row["dev"]["mean_gain_percent"])
        confirm = _slim(_eval(name, rc.CONFIRM, selected["gate"], selected["space"], selected["alpha"], selected["cal"], cache))
        all_six = _slim(_eval(name, rc.ALL_SIX, selected["gate"], selected["space"], selected["alpha"], selected["cal"], cache))
        selected["confirm"] = confirm
        selected["all_six"] = all_six
        selected["confirm_pass"] = bool(confirm["preferred_four_mean"] or confirm["preferred_five_mean"])
        selected["all_six_pass"] = bool(all_six["preferred_four_mean"] or all_six["preferred_five_mean"])
        selected["triple_pass"] = bool(
            (selected["dev"]["preferred_four_mean"] or selected["dev"]["preferred_five_mean"])
            and selected["confirm_pass"]
            and selected["all_six_pass"]
        )
        tracks[name] = selected
        print(
            "SELECTED",
            selected["name"],
            "DEV",
            round(selected["dev"]["mean_gain_percent"], 4),
            "CONFIRM",
            round(confirm["mean_gain_percent"], 4),
            "triple",
            selected["triple_pass"],
            flush=True,
        )
    passed = [row for row in tracks.values() if row["triple_pass"]]
    winner = max(passed, key=lambda row: row["all_six"]["mean_gain_percent"]) if passed else None
    exported = None
    replacement = {"replaced": False, "reason": "no_triple_pass"}
    if winner:
        exported = str(_export(winner["expert"], winner["gate"], winner["space"], winner["alpha"], winner["cal"]))
        replacement = _maybe_replace(winner, Path(exported))
    payload = {
        "created_unix": time.time(),
        "base": "matched_mean_exclude_M6",
        "experts": names,
        "tracks": tracks,
        "winner": None if winner is None else winner["name"],
        "exported_csv": exported,
        "replacement": replacement,
    }
    rc.write(rc.ROOT / "runs" / "round_conclusion.json", payload)
    _notes(payload)
    print("FUSE_DONE", "winner", payload["winner"], "replaced", replacement.get("replaced"), flush=True)
    return payload


def _notes(payload):
    lines = [
        "# model_round_20261029",
        "",
        "基础对照：PathFM-300M、TimeBraid-2.5B、MOMENT-1-large。",
        "融合权重只在 DEV 上从 0.02、0.05、0.08 里选。CONFIRM 盲测。底板是 `matched_mean_exclude_M6`。",
        "",
        "| 专家 | DEV | CONFIRM | ALL_SIX | 过闸 |",
        "|---|---:|---:|---:|:---:|",
    ]
    for name, row in payload["tracks"].items():
        lines.append(
            "| {name} | {dev:.3f}% | {confirm:.3f}% | {all6:.3f}% | {ok} |".format(
                name=name,
                dev=row["dev"]["mean_gain_percent"],
                confirm=row["confirm"]["mean_gain_percent"],
                all6=row["all_six"]["mean_gain_percent"],
                ok="是" if row["triple_pass"] else "否",
            )
        )
    lines.append("")
    if payload["replacement"].get("replaced"):
        lines.append(f"已用 `{payload['winner']}` 替换推荐 CSV。备份为 `candidate_official.before_20261029.csv`。")
    else:
        lines.append("没有方案同时过 DEV、CONFIRM、ALL_SIX。推荐 CSV 保持 `matched_mean_exclude_M6`。")
    for name in ("pathfm_skip.json", "timebraid_errors.json", "moment_errors.json"):
        path = rc.ROOT / "runs" / name
        if path.exists():
            lines.append("")
            lines.append(f"`runs/{name}` 记录了没能产出全部起点预测的原因。")
    (rc.ROOT / "ROUND_NOTES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
