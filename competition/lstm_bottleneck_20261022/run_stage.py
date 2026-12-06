"""Serial orchestration only; registered runner checks immutable sources."""
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parent
for file,args in [
    ("runner.py",["screen"]),
    ("runner.py",["cuda_audit"]),
    ("evaluate.py",["select"]),
    ("audit.py",[]),
]:
    subprocess.run([sys.executable,"-B",str(root/file),*args],check=True)
print("BOTTLENECK_DEV_STAGE_COMPLETE",flush=True)
