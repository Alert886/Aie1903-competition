"""Exercise all twelve frozen DEV composition replays without GPU."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from sync_bundle import sha

ROOT=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    records=[]
    for candidate in json.loads((ROOT/"runs/all_dev_results.json").read_text(encoding="utf-8")):
        for origin in [720,864,1008]:
            output=args.out/candidate["id"]/f"{origin}.npy"
            result=subprocess.run([sys.executable,"-B",str(ROOT/"predict_frozen.py"),
                "--candidate",candidate["id"],"--origin",str(origin),"--out",str(output)],
                text=True,capture_output=True,check=True)
            row=json.loads(result.stdout)
            original=ROOT/f"runs/final/{candidate['id']}/equal_average/{origin}.npy"
            assert sha(output)==sha(original)==row["sha256"]
            records.append(row)
    report=dict(passed=True,count=len(records),rows=records,GPU_used=False,
                replay_source_sha256=sha(ROOT/"predict_frozen.py"))
    (ROOT/"runs/replay_verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps(dict(passed=True,count=len(records))))


if __name__=="__main__":
    main()
