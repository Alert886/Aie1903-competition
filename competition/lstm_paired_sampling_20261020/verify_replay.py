"""Check both official CSV and NPY cache replays, without model inference."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--manifest", type=Path, default=root/"delivery_manifest.json")
parser.add_argument("--out-dir", type=Path, required=True)
args = parser.parse_args()
args.out_dir.mkdir(parents=True, exist_ok=True)
rows = []
for name in ["paired_zero","iid_zero"]:
    for extension in ["npy","csv"]:
        out = args.out_dir/f"{name}_1728.{extension}"
        proc = subprocess.run([sys.executable,"-B",str(root/"predict_frozen.py"),"--candidate",name,
            "--origin","1728","--out",str(out),"--manifest",str(args.manifest)],
            text=True,capture_output=True,check=True)
        claim = json.loads(proc.stdout)
        source = root/f"runs/final/{name}/equal_average"/("1728.npy" if extension=="npy" else "candidate.csv")
        assert out.read_bytes() == source.read_bytes()
        rows.append(dict(candidate=name,extension=extension,**claim))
report = dict(passed=True, count=4, fresh_model_inference=False, rows=rows,
              predict_source_sha256=hashlib.sha256((root/"predict_frozen.py").read_bytes()).hexdigest())
(root/"runs/replay_verification.json").write_text(json.dumps(report,indent=2)+"\n",
                                               encoding="utf-8",newline="\n")
print(json.dumps(dict(passed=True,count=4)))
