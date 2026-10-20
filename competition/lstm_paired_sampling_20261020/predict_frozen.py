"""NumPy-only cache/formula replay. Canonical cached bytes preserve cross-platform reproducibility."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", choices=["paired_zero", "iid_zero"], required=True)
    p.add_argument("--origin", type=int, default=1728, choices=[576,720,864,1008,1152,1439,1728])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=ROOT/"delivery_manifest.json")
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    report = json.loads((ROOT/"runs/confirmation_results.json").read_text(encoding="utf-8"))
    normal = ROOT/f"runs/final/{args.candidate}/normal/equal_average/{args.origin}.npy"
    canonical = ROOT/f"runs/final/{args.candidate}/equal_average/{args.origin}.npy"
    for path in [normal, canonical, ROOT/"runs/frozen.json", ROOT/"runs/confirmation_results.json"]:
        assert sha(path) == manifest["files"][path.relative_to(ROOT).as_posix()]["sha256"]
    base_path = PROJECT/f"lstm_refine_20261018/runs/cache_final/head09_alpha0p25/{args.origin}.npy"
    previous_path = PROJECT/f"lstm_accuracy_next/runs/final/member2/equal_average/{args.origin}.npy"
    for path in [base_path, previous_path]:
        assert sha(path) == report["reference_sha256"][path.relative_to(PROJECT).as_posix()]
    train = PROJECT/"lstm_scratch/data/cell_217_train.csv"
    assert sha(train) == manifest["external_project_dependencies"][train.relative_to(PROJECT).as_posix()]
    values = np.loadtxt(train, delimiter=",", skiprows=1, usecols=tuple(range(1,218)))
    values = values[:args.origin]
    x = np.load(base_path, allow_pickle=False)+.525*(
        np.load(normal, allow_pickle=False)-np.load(previous_path, allow_pickle=False))
    indices = np.arange(args.origin-288, args.origin)
    z = np.clip(np.log(values[indices])-np.log(values[indices-288]), -np.log(3.), np.log(3.))
    block = (indices%288)*6//288
    v = np.stack([np.minimum(.5*z[block==b].var(0),1.) for b in range(6)])
    v = v[((args.origin+np.arange(289))%288)*6//288]
    recomputed = x*(np.exp(np.clip(-.1*v*300000/(x+300000), -np.log(1.5), 0.))*1.0045)
    prediction = np.load(canonical, allow_pickle=False)
    np.testing.assert_allclose(recomputed, prediction, rtol=1e-14, atol=1e-10)
    assert prediction.shape == (289,217) and np.isfinite(prediction).all() and (prediction>=0).all()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.suffix.lower() == ".csv":
        assert args.origin == 1728, "Official CSV replay is only for the final origin"
        csv = canonical.with_name("candidate.csv")
        assert sha(csv) == manifest["files"][csv.relative_to(ROOT).as_posix()]["sha256"]
        args.out.write_bytes(csv.read_bytes())
    else:
        args.out.write_bytes(canonical.read_bytes())
    print(json.dumps(dict(passed=True, input_normal_sha256=sha(normal), output_sha256=sha(args.out),
          max_formula_relative_error=float(np.max(abs(recomputed-prediction)/np.maximum(abs(prediction),1.))),
          canonical_cache_replayed=True, fresh_model_inference=False)))


if __name__ == "__main__":
    main()
