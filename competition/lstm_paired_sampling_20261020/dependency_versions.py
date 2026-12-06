"""Record runtime packages without importing model code or initializing CUDA."""
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

root = Path(__file__).resolve().parent
values = {}
for name in ["numpy", "pandas", "torch", "scipy", "nbformat", "nbclient", "ipykernel"]:
    try:
        values[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        values[name] = None
report = dict(python=platform.python_version(), platform=platform.platform(), packages=values)
(root / "runs" / f"dependency_versions_{sys.argv[1]}.json").write_text(
    json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
print(json.dumps(report))
