"""Fuse every new expert onto matched_mean. DEV selects, CONFIRM stays blind."""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

import round_common as rc

ALPHAS = [0.02, 0.05, 0.08, 0.10, 0.15, 0.20]
CALS = [0.999, 0.9995, 1.0, 1.0005]
SPACES = ("linear", "log1p")
EXPERTS = (
    "tide",
    "timemixer",
    "frets",
    "patchtst",
    "bolt_zeroshot",
    "bolt_head",
    "bolt_full",
)


def _expert_path(name: str, origin: int) -> Path:
    track = "scratch" if name in {"tide", "timemixer", "frets", "patchtst"} else "foundation"
    return rc.pred_path(track, name, origin)


def _available():
    ready = []
    for name in EXPERTS:
        if all(_expert_path(name, o).exists() for o in rc.TRAIN_ORIGINS):
            ready.append(name)
    return ready


def soft_peak(hours: np.ndarray) -> np.ndarray:
    w = np.exp(-0.5 * ((hours - 10) / 2.5) ** 2) + np.exp(-0.5 * ((hours - 19) / 2.5) ** 2)
    return np.clip(w / np.maximum(w.max(), 1e-12), 0.0, 1.0)


def gate_none(origin, base):
    return np.ones(rc.HORIZON, dtype=np.float64)


def gate_soft_peak(origin, base):
    return soft_peak(rc.hour_of_horizon(origin))


def gate_soft_peak_high(origin, base):
    level = base.mean(axis=1)
    return soft_peak(rc.hour_of_horizon(origin)) * (level >= float(np.median(level))).astype(np.float64)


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
    lb = np.log1p(base)
    le = np.log1p(np.maximum(expert, 0.0))
    return np.maximum(np.expm1(lb + alpha * w * (le - lb)), 0.0)


def _load_pair(name, origin):
    return rc.load_matched(origin), np.load(_expert_path(name, origin)).astype(np.float64)


def _predict(name, origin, gate, space, alpha, cal, cache):
    key = (name, origin)
    if key not in cache:
        cache[key] = _load_pair(name, origin)
    base, expert = cache[key]
    pred = blend(base, expert, alpha, GATES[gate](origin, base), space)
    return np.maximum(pred * cal, 0.0), base


def _eval(name, origins, gate, space, alpha, cal, cache):
    data = rc.dataset()
    folds = []
    for origin in origins:
        pred, base = _predict(name, origin, gate, space, alpha, cal, cache)
        y = data.values[origin : origin + rc.HORIZON]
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
                "origin": f["origin"],
                "mean_gain_percent": f["mean_gain_percent"],
                "improved_metrics": f["improved_metrics"],
                "worst_ratio": f["worst_ratio"],
                "metric_gain_percent": f["metric_gain_percent"],
            }
            for f in agg["folds"]
        ],
    }


def _raw_vs_matched(name, origins):
    data = rc.dataset()
    folds = []
    for origin in origins:
        _, expert = _load_pair(name, origin)
        base = rc.load_matched(origin)
        y = data.values[origin : origin + rc.HORIZON]
        folds.append({"origin": origin, **rc.report_vs_reference(y, expert, base)})
    return _slim(rc.aggregate(folds))


def _export(name, gate, space, alpha, cal):
    out_dir = rc.ROOT / "runs" / "final" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = {}
    pred, _ = _predict(name, 1728, gate, space, alpha, cal, cache)
    base_csv = rc.find_matched_dir() / "candidate_official.csv"
    frame = pd.read_csv(base_csv)
    frame[rc.cell_columns()] = pred
    csv_path = out_dir / "candidate_official.csv"
    frame.to_csv(csv_path, index=False)
    return csv_path


def _maybe_replace(winner: dict, csv_path: Path):
    if not winner.get("triple_pass"):
        return {"replaced": False, "reason": "gates_not_passed"}
    backup = rc.OFFICIAL_CSV.with_name("candidate_official.before_20261025.csv")
    if not backup.exists():
        shutil.copy2(rc.OFFICIAL_CSV, backup)
    shutil.copy2(csv_path, rc.OFFICIAL_CSV)
    digest = rc.sha(rc.OFFICIAL_CSV)
    return {"replaced": True, "backup": str(backup), "new_sha256": digest, "name": winner["name"]}


def run():
    rc.verify_matched_csv()
    names = _available()
    if not names:
        raise RuntimeError("no expert has all origin predictions")
    cache = {}
    tracks = {}
    for name in names:
        print("FUSE", name, flush=True)
        raw = _raw_vs_matched(name, rc.DEV)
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
        eligible = [r for r in summary if r["dev"]["preferred_four_mean"] or r["dev"]["preferred_five_mean"]]
        eligible.sort(key=lambda r: (-int(r["dev"]["preferred_five_mean"]), -r["dev"]["mean_gain_percent"]))
        selected = eligible[0] if eligible else max(summary, key=lambda r: r["dev"]["mean_gain_percent"])
        confirm = _slim(_eval(name, rc.CONFIRM, selected["gate"], selected["space"], selected["alpha"], selected["cal"], cache))
        all_six = _slim(_eval(name, rc.ALL_SIX, selected["gate"], selected["space"], selected["alpha"], selected["cal"], cache))
        selected["confirm"] = confirm
        selected["all_six"] = all_six
        selected["raw_dev"] = raw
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
    winner = max(passed, key=lambda r: r["all_six"]["mean_gain_percent"]) if passed else None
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
        "# model_round_20261025",
        "",
        "新结构从零训练：TiDE、TimeMixer、FreTS、PatchTST。",
        "新基础模型：Chronos-Bolt-small 的零样本、输出头微调、全量微调。",
        "超参只在 DEV 上选，CONFIRM 盲测。对照底板是 `matched_mean_exclude_M6`。",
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
    replaced = payload["replacement"].get("replaced")
    lines.append("")
    if replaced:
        lines.append(f"已用 `{payload['winner']}` 替换推荐 CSV。备份为 `candidate_official.before_20261025.csv`。")
    else:
        lines.append("没有方案同时过 DEV、CONFIRM、ALL_SIX。推荐 CSV 保持 `matched_mean_exclude_M6`。")
    (rc.ROOT / "ROUND_NOTES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
