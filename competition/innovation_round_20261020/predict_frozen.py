"""CPU replay of the retained frozen recipe from hashed model-output caches."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent
P = R.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(manifest, origin):
    item = manifest["origins"][str(origin)]
    for name, h in item["required_inputs"].items():
        assert sha(P / name) == h, name
    def load(name):
        return np.load(P / name, allow_pickle=False).astype(float)
    g = load(item["baseline"])
    if manifest["kind"] == "subspace":
        def point(name):
            raw = load(name)
            assert raw.shape == (9, 217, 289)
            return np.maximum(raw[4].T, 0)
        q = np.stack([point(n) for n in item["members"]]).mean(0)
        delta = q - point(item["joint"])
    else:
        delta = load(item["point"]) - load(item["prior"])
    direction = np.clip(g / (g + 1e6) * delta, -.5 * g, .5 * g)
    p = g + np.stack([direction, g], -1) @ np.array(manifest["coefficients"])
    assert p.shape == (289, 217) and np.isfinite(p).all() and (p >= 0).all()
    expected = item["expected_prediction"]
    assert sha(P / expected["path"]) == expected["sha256"]
    np.testing.assert_array_equal(p, load(expected["path"]))
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", type=int, default=1728)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((R / "replay_manifest.json").read_text(encoding="utf-8"))
    assert sha(Path(__file__)) == manifest["source_sha256"]
    if args.verify_only:
        for origin in manifest["origins"]:
            replay(manifest, int(origin))
        print("PASS: all seven frozen forecasts replay exactly; no fitting or scoring.")
        return
    if not args.output:
        parser.error("Specify --output new.csv (or .npy), or --verify-only.")
    assert not args.output.exists(), "Refusing to overwrite an existing candidate."
    p = replay(manifest, args.origin)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".npy":
        np.save(args.output, p)
    elif args.output.suffix.lower() == ".csv":
        item = manifest["origins"][str(args.origin)]
        df = pd.DataFrame(p, columns=manifest["columns"])
        df.insert(0, "timestamp", item["timestamps"])
        df.to_csv(args.output, index=False, lineterminator="\n")
    else:
        parser.error("Output must be .npy or .csv.")
    print(f"Saved {args.output}; 289 rows, 217 nonnegative finite predictions.")


if __name__ == "__main__":
    main()
