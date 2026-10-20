"""Build or verify an allowlisted immutable delivery manifest."""
import argparse
import json
from pathlib import Path
from sync_bundle import files, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["build", "verify"])
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    manifest = root / "delivery_manifest.json"
    if args.mode == "build":
        assert not manifest.exists(), "Manifest already sealed"
        reg = json.loads((root / "runs/registration.json").read_text(encoding="utf-8"))
        deps = dict(reg["reference_dev_hashes"])
        deps.update({k: v for k, v in reg["sources"].items() if not k.startswith(root.name + "/")})
        deps.update({
            "lstm_scratch/data/cell_217_train.csv": reg["data"]["train_sha256"],
            "lstm_scratch/data/cell_217_test.csv": reg["data"]["test_sha256"],
        })
        gate = json.loads((root / "runs/gate_verification_linux.json").read_text(encoding="utf-8"))
        deps.update(gate["authority_source_sha256"])
        diag = json.loads((root / "research/prefix_revision_diagnostic.json").read_text(encoding="utf-8"))
        payload = dict(
            status="sealed_DEV_empty_freeze", CONF_read=False,
            scope="Own source, audit, all DEV checkpoints and predictions; external dependencies are separately enumerated.",
            excluded=[".!!!* (not stat'ed or opened)", "__pycache__", ".ipynb_checkpoints", "unlisted extensions"],
            files={p.relative_to(root).as_posix(): dict(sha256=sha(p), bytes=p.stat().st_size)
                   for p in files(root) if p != manifest},
            external_project_dependencies=deps,
            optional_research_diagnostic_weights={x["checkpoint"]: x["checkpoint_sha256"] for x in diag["rows"]},
        )
        manifest.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8", newline="\n")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    for rel, item in data["files"].items():
        assert not any(x.startswith(".!!!") or x == ".." for x in Path(rel).parts)
        path = root / rel
        assert path.stat().st_size == item["bytes"] and sha(path) == item["sha256"], rel
    for rel, expected in data["external_project_dependencies"].items():
        assert sha(root.parent / rel) == expected, rel
    print(json.dumps(dict(passed=True, files=len(data["files"]),
                          external_dependencies=len(data["external_project_dependencies"]),
                          manifest_sha256=sha(manifest),
                          total_bytes=sum(x["bytes"] for x in data["files"].values()))))


if __name__ == "__main__":
    main()
