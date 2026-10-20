"""Check frozen bindings and reference file bytes without loading predictions or labels."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
EXPECTED_GLOBAL = "92bab1a7e6c6e59b4f190f8846bb4cab19e05d8a1d10522893acf28b3c854655"
REFERENCES = [
    "volatility_subsets_20261019/runs/final/pure/gated_t300000_cell_block_exclude_M3",
    "lstm_refine_20261018/runs/cache_final/head09_alpha0p25",
    "lstm_accuracy_next/runs/final/member2/equal_average",
    "lstm_accuracy_next/runs/final/ensemble/equal_average",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("location", choices=["local", "remote"])
    args = parser.parse_args()
    freeze_path = PROJECT/"innovation_round_20261020/global_frozen.json"
    assert sha(freeze_path) == EXPECTED_GLOBAL
    global_freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    reg = json.loads((ROOT/"runs/registration.json").read_text(encoding="utf-8"))
    assert global_freeze["confirmation_authorized"]
    assert global_freeze["pure_order"] == ["paired_zero_step100", "iid_zero_step100"]
    files = dict(reg["sources"])
    files.update({(ROOT/x).relative_to(PROJECT).as_posix(): sha(ROOT/x)
                  for x in ["runs/registration.json", "runs/frozen.json"]})
    for rel, expected in files.items():
        assert global_freeze["files"][rel] == expected
        assert sha(PROJECT/rel) == expected, rel
    inventory = {}
    for folder in REFERENCES:
        for origin in [576, 720, 864, 1008, 1152, 1439, 1728]:
            rel = f"{folder}/{origin}.npy"
            path = PROJECT/rel
            inventory[rel] = dict(exists=path.exists(), sha256=sha(path) if path.exists() else None)
    report = dict(passed=True, global_frozen_sha256=EXPECTED_GLOBAL, bound_sources=len(files),
                  reference_inventory=inventory, prediction_arrays_loaded=False,
                  labels_loaded=False, CONF_scored=False, GPU_started=False)
    output = ROOT/f"runs/confirmation_preparation_{args.location}.json"
    output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps(dict(passed=True, bound_sources=len(files), available=sum(x["exists"] for x in inventory.values()),
                          missing=[p for p,v in inventory.items() if not v["exists"]])))


if __name__ == "__main__":
    main()
