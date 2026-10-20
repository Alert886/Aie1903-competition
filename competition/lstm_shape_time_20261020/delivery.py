"""Sealed source/binary dependency inventory for parent GitHub publication."""
import argparse
import json
from pathlib import Path
from sync_bundle import files,sha

ROOT=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["build","verify"])
    a=p.parse_args()
    output=ROOT/"delivery_manifest.json"
    if a.mode=="build":
        assert not output.exists(),"Already sealed"
        reg=json.loads((ROOT/"runs/registration.json").read_text(encoding="utf-8"))
        frozen=json.loads((ROOT/"runs/frozen.json").read_text(encoding="utf-8"))
        assert json.loads((ROOT/"runs/independent_audit.json").read_text(encoding="utf-8"))["passed"]
        deps=dict(reg["reference_DEV_hashes"])
        deps.update({p:h for p,h in reg["sources"].items() if not p.startswith(ROOT.name+"/")})
        composition=json.loads((ROOT/"runs/composition_audit.json").read_text(encoding="utf-8"))
        deps.update({row["source"]:row["source_sha256"] for row in composition["historical_iid_zero_replay"]})
        deps.update({"lstm_scratch/data/cell_217_train.csv":reg["data"]["train_sha256"],
                     "lstm_scratch/data/cell_217_test.csv":reg["data"]["test_sha256"]})
        manifest=dict(status="sealed_DEV_"+frozen["status"],scope="18 runs, 36 checkpoints, fixed DEV predictions, failures and audits",
            excluded=["unknown .!!!* before stat/open","dotfiles","__pycache__","unlisted extensions"],
            files={f.relative_to(ROOT).as_posix():dict(sha256=sha(f),bytes=f.stat().st_size) for f in files(ROOT) if f!=output},
            external_project_dependencies=deps)
        output.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n",encoding="utf-8",newline="\n")
    manifest=json.loads(output.read_text(encoding="utf-8"))
    for p,row in manifest["files"].items():
        assert ".." not in Path(p).parts and not any(x.startswith(".!!!") for x in Path(p).parts)
        file=ROOT/p
        assert sha(file)==row["sha256"] and file.stat().st_size==row["bytes"],p
    for p,h in manifest["external_project_dependencies"].items():
        assert sha(ROOT.parent/p)==h,p
    print(json.dumps(dict(passed=True,files=len(manifest["files"]),dependencies=len(manifest["external_project_dependencies"]),
                         bytes=sum(x["bytes"] for x in manifest["files"].values()),manifest_sha256=sha(output))))


if __name__=="__main__":
    main()
