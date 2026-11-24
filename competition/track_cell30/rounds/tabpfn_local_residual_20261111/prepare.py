"""Pack strictly causal foundation features for offline local PFN inference."""

import importlib.util
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/"foundation_exact_risk_residual_20261111"
sys.path.insert(0, str(PRIOR))
spec = importlib.util.spec_from_file_location("foundation_causal_features", PRIOR/"train.py")
features = importlib.util.module_from_spec(spec)
spec.loader.exec_module(features)
core = features.core


def prepare(origin):
    path = HERE/"inputs"/f"{origin}.npz"
    if path.exists():
        raise FileExistsError(path)
    weekday = origin-290
    arrays = features.prepare(weekday)
    packed = {k:arrays[k] for k in ("future_x", "future_ref", "future_scale")}
    n = len(arrays["train_y"])
    contexts = {}
    for seed in (1903, 42):
        rng = np.random.default_rng(seed)
        indices = np.concatenate([np.sort(rng.choice(np.arange(j, n, 30), size=min(68, n//30), replace=False))
                                  for j in range(30)])
        assert len(indices) <= 2040 and np.unique(indices).size == len(indices)
        label_rows = 288+indices//30
        assert label_rows.max() < weekday
        scale = arrays["train_scale"][indices]
        target = (arrays["train_y"][indices]-arrays["train_ref"][indices])/scale
        for key, value in {"x": arrays["train_x"][indices], "target": target,
                           "indices": indices, "raw_y": arrays["train_y"][indices],
                           "ref": arrays["train_ref"][indices], "scale": scale}.items():
            packed[f"s{seed}_{key}"] = value
        contexts[str(seed)] = {"rows": len(indices), "min_label_weekday": int(label_rows.min()),
                               "max_label_weekday": int(label_rows.max())}
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, **packed)
    core.write(path.with_suffix(".json"), {"origin_original": origin, "origin_weekday": weekday,
        "input_sha256": core.sha(path), "preparer_sha256": core.sha(Path(__file__)),
        "feature_source_sha256": core.sha(PRIOR/"train.py"), "clock_source_sha256": core.sha(Path(features.clock.__file__)),
        "weekday_sha256": core.sha(features.WEEKDAY), "bank_sha256": core.sha(features.BANK),
        "plan_sha256": core.sha(HERE/"PLAN.json"), "future_truth_present": False, "sunday_labels_used": False,
        "feature_count": int(arrays["future_x"].shape[-1]), "contexts": contexts})
    print(origin, path.stat().st_size, contexts, flush=True)


if __name__ == "__main__":
    for origin in (861, 1150):
        prepare(origin)
