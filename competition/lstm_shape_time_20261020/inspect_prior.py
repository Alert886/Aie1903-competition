"""Allowlisted source-only deduplication; no unknown-file stat or forecast scoring."""
import hashlib
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
SKIP = {"runs","output",".git","__pycache__","records","source_snapshots","revisions",
        "prebinding_snapshots","replay_inputs","data","tests"}
TERMS = {
    "shape_time_alignment":r"DILATE|soft.?dtw|dynamic.?time.?warp|temporal.?distortion",
    "spectral_loss":r"FreDF|rfft|frequency.{0,12}loss|loss.{0,12}frequency",
    "spectral_augmentation":r"FrAug|frequency.{0,12}augment|spectral.{0,12}augment",
}


def walk(directory):
    with os.scandir(directory) as entries:
        for entry in sorted(entries,key=lambda x:x.name):
            if entry.name.startswith(".!!!") or entry.name.startswith(".") or entry.name in SKIP:
                continue
            if entry.is_dir(follow_symlinks=False):
                yield from walk(Path(entry.path))
            elif (Path(entry.name).suffix in {".py",".md"} or
                  entry.name in {"protocol.json","protocol_draft.json","proposal.json"}) and entry.is_file(follow_symlinks=False):
                yield Path(entry.path)


def main():
    directories = []
    with os.scandir(PROJECT) as entries:
        for entry in entries:
            if entry.name.startswith(".!!!") or entry.name == ROOT.name:
                continue
            if entry.name.startswith("lstm_") or entry.name in {"damping_20261019","level_memory_20261019"}:
                if entry.is_dir(follow_symlinks=False):
                    directories.append(Path(entry.path))
    records = []
    for directory in sorted(directories):
        for path in walk(directory):
            raw=path.read_bytes()
            lines=raw.decode("utf-8-sig",errors="replace").splitlines()
            hits={key:[dict(line=i,text=line[:350]) for i,line in enumerate(lines,1) if re.search(pattern,line,re.I)]
                  for key,pattern in TERMS.items()}
            records.append(dict(path=path.relative_to(PROJECT).as_posix(),
                                sha256=hashlib.sha256(raw).hexdigest(),
                                matches={k:v[:10] for k,v in hits.items() if v}))
    report=dict(scope="Source, protocol and README only; no model/result arrays; excludes unknown entries before stat",
                folders=[x.name for x in sorted(directories)],files=records,
                shape_time_hits=[x["path"] for x in records if "shape_time_alignment" in x["matches"]],
                spectral_loss_hits=[x["path"] for x in records if "spectral_loss" in x["matches"]])
    out=ROOT/"research/prior_inventory.json"
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps(dict(folders=len(directories),files=len(records),shape_time_hits=report["shape_time_hits"],
                          spectral_loss_hits=report["spectral_loss_hits"]),ensure_ascii=False))


if __name__=="__main__":
    main()
