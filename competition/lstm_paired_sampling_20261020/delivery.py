"""Allowlisted publication manifest; unknown .!!! entries remain untouched."""
import argparse
import json
from pathlib import Path
from sync_bundle import files, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["build","verify"])
    parser.add_argument("--manifest-out", type=Path, help="Optional staging manifest outside this directory.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    path = args.manifest_out or root/"delivery_manifest.json"
    if args.mode == "build":
        assert not path.exists(), "Already sealed"
        reg = json.loads((root/"runs/registration.json").read_text(encoding="utf-8"))
        result = json.loads((root/"runs/confirmation_results.json").read_text(encoding="utf-8"))
        token = json.loads((root/"runs/confirmation_authorization.json").read_text(encoding="utf-8"))
        dependencies = dict(result["reference_sha256"])
        dependencies.update(reg["reused_DEV_files"])
        dependencies.update({p:h for p,h in reg["sources"].items() if not p.startswith(root.name+"/")})
        dependencies.update({
            "lstm_scratch/data/cell_217_train.csv":reg["data"]["train_sha256"],
            "lstm_scratch/data/cell_217_test.csv":reg["data"]["test_sha256"],
            "lstm_origin_consistency_20261020/delivery_manifest.json":reg["origin_delivery_manifest_sha256"],
            token["global_frozen_path"]:token["global_frozen_sha256"],
        })
        manifest = dict(status="sealed_fixed_confirmation_no_reselection",
            scope="All own source, checks, 24 new checkpoints, ALL7 3seed/mean predictions, two official CSVs and notebook.",
            original_consistency_result="empty_freeze_unchanged",
            excluded=[".!!!* (not stat'ed or opened)","__pycache__",".ipynb_checkpoints","unlisted extensions"],
            files={p.relative_to(root).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size)
                   for p in files(root) if p != path},
            external_project_dependencies=dependencies)
        path.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n",encoding="utf-8",newline="\n")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for rel, value in manifest["files"].items():
        assert not any(x.startswith(".!!!") or x==".." for x in Path(rel).parts)
        p = root/rel
        assert p.stat().st_size==value["bytes"] and sha(p)==value["sha256"],rel
    for rel,h in manifest["external_project_dependencies"].items():
        assert sha(root.parent/rel)==h,rel
    print(json.dumps(dict(passed=True,files=len(manifest["files"]),
        external_dependencies=len(manifest["external_project_dependencies"]),
        bytes=sum(x["bytes"] for x in manifest["files"].values()),manifest_sha256=sha(path))))


if __name__=="__main__":
    main()
