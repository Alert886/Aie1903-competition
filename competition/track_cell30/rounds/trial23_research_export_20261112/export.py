"""Export frozen Trial23 for a user-requested exploratory official test."""
import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROUNDS = HERE.parent
P23 = ROUNDS / "regularized_maximin_20261112"
P15 = ROUNDS / "crossseries_forecast_risk_20261111"
P16 = ROUNDS / "cisco_aligned_rollout_20261111"
CROSS = HERE / "crossseries"
BASE = ROUNDS / "guarded_affine_weekday_20261109/references/CELL30_20261108_SECOND_GUARDED.csv"
OUTPUT = "cell30_TRIAL23_REGULARIZED_RESEARCH_1728_20261112.csv"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def write(p, value):
    Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def guard():
    plan = read(HERE / "EXPORT_PLAN.json")
    for name, expected in plan["frozen_sources"].items():
        assert sha(HERE / name) == expected, name
    assert sha(BASE) == "22c197a4ec2404bfd94e8bd6fd55cdebe80af8bf792f45ffcb9daa3debb08862"
    assert not read(P23 / "post_evaluation.json")["offline_gate_passed"]
    assert len(read(P23 / "selection.json")["weights"]) == 25
    return plan


def plan():
    if (HERE / "EXPORT_PLAN.json").exists():
        raise FileExistsError("EXPORT_PLAN.json")
    sources = [Path(__file__), BASE, P23 / "selection.json", P23 / "study.py",
               P23 / "postfreeze.py", P23 / "post_evaluation.json",
               P15 / "prepare.py", P15 / "common.py", P15 / "run_bank.py",
               P15 / "train_teachers.py", P15 / "PLAN.json", P16 / "rollout.py",
               P16 / "run_cisco.py", HERE / "aligned_final.py", HERE / "train_final.py"]
    import os
    write(HERE / "EXPORT_PLAN.json", {
        "purpose": "User requested a current Cell30 CSV for their own official exploratory test; export only, no blend optimization or portal action.",
        "candidate_status": "Research only: Trial23 failed 1439/legacy validation, accepted improvements remains zero; not an approved upgrade.",
        "weights": "Exactly frozen Trial23 25 coefficients; no fitting, scaling or searching new blend weights.",
        "formula": "Exactly Trial23 postfreeze.formula on immutable Second Guarded official base; clip additive correction pointwise to +/-9% of base.",
        "final_training": "Extend the same causal daily cross-series recipe to n=1438: anchors 288/576/864/1152, first min(288,n-anchor) released labels only. Original seven-family teacher1728 is reused. Same 90 trees, 2 seeds, risk losses and hyperparameters. No current/future target labels.",
        "native_banks": "Reuse completed 288/576/864 banks; generate only1152/1438 for Chronos/Cisco and aligned Cisco1438 using existing frozen weights. Native30 stage0 is computed and compared exactly with aligned stage0.",
        "peer_graph": "Same target29, top8 log-Pearson and ridge.1 constrained NNLS, fitted on visible prefix1438 only.",
        "data_boundary": "Original rows290..1727 only for new inputs/labels/stats; Sunday DEV/reserve never read. Existing Second Guarded has declared historical Sunday inheritance.",
        "output": OUTPUT, "official_scored": False, "official_upload": False,
        "historical_result": read(P23 / "post_evaluation.json")["weekday_proxy"],
        "frozen_sources": {Path(os.path.relpath(p, HERE)).as_posix(): sha(p) for p in sources}
    })


def prepare():
    guard()
    CROSS.mkdir(exist_ok=False)
    for name in ("PLAN.json", "common.py", "prepare.py", "preflight.py", "run_bank.py", "train_teachers.py", "source_preflight.json"):
        shutil.copy2(P15 / name, CROSS / name)
    (CROSS / "checkpoints").mkdir()
    for family in ("chronos", "cisco"):
        shutil.copy2(P15 / "checkpoints" / f"{family}.json", CROSS / "checkpoints" / f"{family}.json")
    (CROSS / "inputs").mkdir()
    for n in (288, 576, 864):
        src = P15 if n != 864 else P23 / "diagnostic/crossseries"
        for extension in ("npz", "json"):
            shutil.copy2(src / "inputs" / f"{n}.{extension}", CROSS / "inputs" / f"{n}.{extension}")
            for family in ("chronos", "cisco"):
                (CROSS / f"bank_{family}").mkdir(exist_ok=True)
                shutil.copy2(src / f"bank_{family}" / f"{n}.{extension}", CROSS / f"bank_{family}" / f"{n}.{extension}")
    sys.path.insert(0, str(P15))
    reader = load("export_prefix_reader", P15 / "prepare.py")
    for n in (1152, 1438):
        history, dates, names, difference = reader.load_prefix(n)
        future = pd.date_range(dates[-1] + pd.Timedelta(minutes=5), periods=289, freq="5min")
        out = CROSS / "inputs" / f"{n}.npz"
        np.savez_compressed(out, history=history, timestamps=dates.asi8,
                            future_timestamps=future.asi8, columns=np.array(names))
        write(out.with_suffix(".json"), {
            "origin_weekday": n, "max_label_weekday": n-1, "shape": list(history.shape),
            "sunday_observations_parsed": 0, "future_truth_present": False,
            "input_sha256": sha(out), "preparer_sha256": sha(CROSS / "prepare.py"),
            "helper_sha256": sha(CROSS / "common.py"), "plan_sha256": sha(CROSS / "PLAN.json"),
            "preflight_sha256": sha(CROSS / "source_preflight.json"),
            "mapping_max_difference_on_visible_prefix": difference,
            "export_plan_sha256": sha(HERE / "EXPORT_PLAN.json"), "serializer_sha256": sha(Path(__file__))
        })
    for name, source in (("rollout.py", P16 / "rollout.py"), ("cisco_heads.py", P16 / "run_cisco.py")):
        shutil.copy2(source, HERE / name)
    files = [HERE / "aligned_final.py", HERE / "EXPORT_PLAN.json", HERE / "rollout.py", HERE / "cisco_heads.py"]
    files += [f for f in CROSS.rglob("*") if f.is_file() and not any(x.startswith("bank_") for x in f.relative_to(CROSS).parts)]
    write(HERE / "server_assets.json", {f.relative_to(HERE).as_posix(): sha(f) for f in files})
    print("FINAL_VISIBLE_INPUTS_PREPARED", flush=True)


def verify_banks():
    guard()
    for n in (288, 576, 864, 1152, 1438):
        inp = CROSS / "inputs" / f"{n}.npz"
        im = read(inp.with_suffix(".json"))
        assert im["input_sha256"] == sha(inp) and im["max_label_weekday"] == n-1
        assert im["sunday_observations_parsed"] == 0 and not im["future_truth_present"]
        for family in ("chronos", "cisco"):
            p = CROSS / f"bank_{family}" / f"{n}.npz"
            m = read(p.with_suffix(".json"))
            for key, file in {"forecast_sha256": p, "input_sha256": inp,
                              "worker_sha256": CROSS / "run_bank.py", "helper_sha256": CROSS / "common.py",
                              "plan_sha256": CROSS / "PLAN.json", "checkpoint_sha256": CROSS / "checkpoints" / f"{family}.json"}.items():
                assert m[key] == sha(file), (n, family, key)
            assert m["max_label_weekday"] == n-1
            with np.load(p, allow_pickle=False) as b, np.load(inp, allow_pickle=False) as a:
                assert b["support"].shape == (21 if family == "chronos" else 15, 289, 217)
                assert np.isfinite(b["support"]).all() and (b["support"] >= 0).all()
                assert np.isfinite(b["native_point"]).all()
                np.testing.assert_array_equal(b["future_timestamps"], a["future_timestamps"])
    aligned = HERE / "aligned1438.npz"
    meta = read(aligned.with_suffix(".json"))
    assert meta["forecast_sha256"] == sha(aligned) and meta["input_sha256"] == sha(CROSS / "inputs/1438.npz")
    assert meta["native_first128_exact"] and meta["max_label_weekday"] == 1437


def train():
    verify_banks()
    subprocess.run([sys.executable, "-X", "utf8", str(HERE / "train_final.py")], check=True)


def export():
    verify_banks()
    out = HERE / OUTPUT
    if out.exists():
        raise FileExistsError(out)
    sys.path.insert(0, str(P23))
    old = load("export_trial23_post", P23 / "postfreeze.py")
    assert old.study.identity() == read(P23 / "selection.json")["identity"]
    frozen_phase = read(P23 / "POSTFREEZE_PLAN.json")
    assert frozen_phase["selection_sha256"] == sha(P23 / "selection.json")
    peer = old.peer
    with np.load(CROSS / "inputs/1438.npz", allow_pickle=False) as a:
        history = a["history"].copy()
        future = a["future_timestamps"].copy()
    teachers = []
    model_records = []
    for seed in (1903, 42):
        p = CROSS / "trained" / f"1438_pooled217_s{seed}.npz"
        meta = read(p.with_suffix(".json"))
        assert meta["forecast_sha256"] == sha(p) and meta["max_training_label_weekday"] == 1437
        assert meta["train_rows"] == 1150*217 and not meta["sunday_used"]
        for item in meta["models"]:
            assert item["model_sha256"] == sha(CROSS / "trained/models" / item["model_file"])
        for key, expected in meta["bank_sources"].items():
            n, family = key.split("_")
            assert sha(CROSS / f"bank_{family}" / f"{n}.npz") == expected
        with np.load(p, allow_pickle=False) as a:
            teachers.append(a["cell30"].copy())
        model_records.append(meta)
    indices, weights, mu, graph = peer.fit_graph(history, "target29")
    peers = []
    for family in ("chronos", "cisco"):
        with np.load(CROSS / f"bank_{family}/1438.npz", allow_pickle=False) as a:
            support, point = peer.transfer(a["support"], a["native_point"], indices, weights, mu)
            peers.append(peer.risk_heads(support, point, a["levels"]))
    with np.load(HERE / "aligned1438.npz", allow_pickle=False) as a:
        aligned = a["cell30"].copy()
    parts = (old.foundation.teacher(1728), aligned, np.stack(teachers), *peers)
    base = pd.read_csv(BASE)
    p = base.iloc[:, 1:].to_numpy(float)
    assert p.shape == (289, 30) and (p > 0).all() and np.isfinite(p).all()
    np.testing.assert_array_equal(pd.to_datetime(base.iloc[:, 0]).astype("int64"), future)
    beta = np.asarray(read(P23 / "selection.json")["weights"], dtype=float)
    directions = old.formula(p, parts)
    assert directions.shape == (289*30, 25) and np.isfinite(directions).all()
    raw = (directions @ beta).reshape(p.shape)
    q = p + np.clip(raw, -.09*p, .09*p)
    assert np.isfinite(q).all() and (q >= 0).all()
    result = base.copy()
    result.iloc[:, 1:] = q
    result.to_csv(out, index=False, float_format="%.17g")
    check = pd.read_csv(out)
    assert check.shape == (289, 31) and list(check.columns) == list(base.columns)
    np.testing.assert_array_equal(check.iloc[:, 0], base.iloc[:, 0])
    np.testing.assert_allclose(check.iloc[:, 1:].to_numpy(), q, rtol=1e-14, atol=1e-8)
    assert np.max(np.abs(q/p-1)) <= .09+1e-12
    np.savez_compressed(HERE / "final_components.npz", foundation=parts[0], aligned_cisco=parts[1],
                        crossseries=parts[2], peer_chronos=parts[3], peer_cisco=parts[4],
                        future_timestamps=future, indices=indices, peer_weights=weights, mu=mu,
                        directions=directions, raw_delta=raw, prediction=q)
    write(HERE / "EXPORT_REPORT.json", {
        "csv": OUTPUT, "csv_sha256": sha(out), "shape": list(check.shape),
        "base_sha256": sha(BASE), "selection_sha256": sha(P23 / "selection.json"),
        "export_plan_sha256": sha(HERE / "EXPORT_PLAN.json"), "components_sha256": sha(HERE / "final_components.npz"),
        "weights": beta.tolist(), "source_case": "Second Guarded official CSV, not historical probability proxy",
        "clip_count": int(np.count_nonzero(raw != np.clip(raw, -.09*p, .09*p))),
        "max_relative_change": float(np.max(np.abs(q/p-1))),
        "changed_values": int(np.count_nonzero(q != p)), "graph": graph,
        "teacher_train_rows": 1150*217, "training_label_first": 288, "training_label_last": 1437,
        "new_sunday_used": False, "new_future_truth_used": False,
        "official_scored": False, "approved_upgrade": False,
        "historical_offline_gate_passed": False, "accepted_improvements": 0,
        "warning": "Exploratory export explicitly requested by user after optimization. Trial23 historical1439/legacy failures remain; no claim of official improvement or all-five nonregression. Exact historical Second Guarded replay is unavailable.",
        "formal_time_start": str(check.iloc[0, 0]), "formal_time_end": str(check.iloc[-1, 0])
    })
    print("RESEARCH_CSV_EXPORTED", out.name, sha(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "prepare", "train", "export"))
    globals()[parser.parse_args().stage]()
