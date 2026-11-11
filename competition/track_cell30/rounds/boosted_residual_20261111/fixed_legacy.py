"""Cache prediction-only legacy artifacts without executing any score verifier."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/"second_guarded_residual_20261111"
sys.path.insert(0, str(PRIOR))
import residual as core


def prepare():
    path = HERE/"legacy_predictions.npz"
    if path.exists():
        raise FileExistsError(path)
    spec = importlib.util.spec_from_file_location("prediction_only_frozen", core.FROZEN/"replay_overall.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Never call verify(): it calculates locked scores before correction freeze.
    # Read the inherited prefix required for the original frozen cap, no future labels.
    train_prefix = pd.read_csv(core.FROZEN/"cell_30_train.csv", nrows=1439).iloc[:, 1:].to_numpy(float)
    dev = core.read(core.FROZEN/"selection/development_parameters.json")
    params = {o: dev[str(o)]["flow"] for o in core.FIT}
    params[1439] = core.read(core.FROZEN/"selection/locked_parameters.json")["flow"]
    predictions = {}
    for o in core.ORIGINS:
        with np.load(core.FROZEN/f"origins/{o}.npz", allow_pickle=False) as data:
            predictions[f"Frozen_{o}"] = module.reproduce(data["reference"], data["quantiles"],
                                                           params[o], 1.5*train_prefix[:o].max(0))
    registry = {"R65": ("round65_cell30_seven_family_grand_pareto_20261104", "causal_selected"),
                "R81": ("round81_cell30_eight_phase_harmonic_bayes_20261104", "c30_r81_eight_phase_ultra_mae_rmse"),
                "R83": ("round83_cell30_sunday16h_upweighted_20261105", "c30_r83_sunday16h_peak_mae_rmse")}
    for name, (directory, stem) in registry.items():
        for o in core.ORIGINS:
            predictions[f"{name}_{o}"] = np.load(core.ROOT/directory/"predictions"/str(o)/f"{stem}.npy", allow_pickle=False)
    np.savez_compressed(path, **predictions)
    core.write(path.with_suffix(".json"), {"sha256": core.sha(path), "preparer_sha256": core.sha(Path(__file__)),
        "contains_truth_arrays": False, "score_functions_called": False,
        "inherited_sunday_exposure": "fixed legacy artifacts only; not a new residual fitting input",
        "predictions": {k: core.hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k, v in predictions.items()}})
    print("Prediction-only legacy cache prepared", flush=True)


def load(origins):
    path = HERE/"legacy_predictions.npz"
    metadata = core.read(path.with_suffix(".json"))
    if metadata["sha256"] != core.sha(path) or metadata["preparer_sha256"] != core.sha(Path(__file__)):
        raise ValueError("Fixed legacy cache identity changed")
    with np.load(path, allow_pickle=False) as data:
        return {name: {o: data[f"{name}_{o}"].copy() for o in origins} for name in ("Frozen", "R65", "R81", "R83")}


if __name__ == "__main__":
    prepare()
