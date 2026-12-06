"""Seal locally completed parent-owned experiment folders without modifying them."""
from pathlib import Path
import hashlib
import importlib.metadata as md
import json
import os
import sys

R=Path(__file__).resolve().parent
P=R.parent
PROJECTS=["innovation_round_20261020","foundation_groups_20261020",
          "foundation_subspace_20261020","sampling_bridge_20261020"]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    report=json.loads((R/"final_audit.json").read_text(encoding="utf-8"))
    assert report["passed"] and report["cumulative_goal_met"]
    files={}
    for project in PROJECTS:
        for parent,dirs,names in os.walk(P/project):
            dirs[:]=[d for d in dirs if not d.startswith((".!!!",".venv")) and d!="__pycache__"]
            for name in names:
                if name.startswith(".!!!") or name=="delivery_manifest.json":
                    continue
                path=Path(parent)/name
                assert not path.is_symlink()
                files[path.relative_to(P).as_posix()]=dict(sha256=sha(path),bytes=path.stat().st_size)
    out=R/"delivery_manifest.json"
    assert not out.exists()
    out.write_text(json.dumps(dict(
        files=files,python=sys.version,
        versions={k:md.version(k) for k in ["numpy","pandas","scipy","nbformat","nbclient"]},
        final_audit_sha256=sha(R/"final_audit.json"),
        selected=report["selected"]["name"],cumulative_goal_met=True,
        gpu_jobs_finished=True,official_submission=False),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("PARENT_DELIVERY_SEALED",len(files),sum(x["bytes"] for x in files.values()),sha(out))


if __name__=="__main__":
    main()
