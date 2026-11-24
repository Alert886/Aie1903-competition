"""Restore one fixed public checkpoint in an isolated Chronos environment."""

import hashlib
import json
import subprocess
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV = HERE/"env"
PYTHON = ENV/"bin/python"
PARENT = Path("/opt/aie-train/lib/python3.12/site-packages")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if not PYTHON.exists():
        subprocess.run(["/opt/aie-train/bin/python", "-m", "venv", str(ENV)], check=True)
    site = next((ENV/"lib").glob("python*/site-packages"))
    (site/"parent_training_env.pth").write_text(str(PARENT)+"\n")
    # Verify parentTorch is visible BEFORE pip; otherwise fail instead of redownloadingCUDA.
    subprocess.run([str(PYTHON), "-c", "import torch; print('REUSE_TORCH',torch.__version__,torch.__file__)"], check=True)
    subprocess.run([str(PYTHON), "-m", "pip", "install", "chronos-forecasting==2.3.2", "transformers==4.57.6"], check=True)
    subprocess.run([str(PYTHON), "-c", "from chronos import Chronos2Pipeline; import transformers; print('IMPORT_OK',transformers.__version__)"], check=True)
    weights = HERE/"weights"
    weights.mkdir(exist_ok=True)
    revision = "29ec3766d36d6f73f0696f85560a422f50e8498c"
    records = []
    for name in ("config.json", "model.safetensors", "README.md"):
        path = weights/name
        if not path.exists():
            temp = path.with_suffix(path.suffix+".part")
            with urllib.request.urlopen(f"https://huggingface.co/amazon/chronos-2/resolve/{revision}/{name}", timeout=120) as response, temp.open("wb") as output:
                while chunk := response.read(8*1024*1024):
                    output.write(chunk)
            temp.rename(path)
        if name == "model.safetensors":
            assert path.stat().st_size == 477930472
            assert sha(path) == "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42"
        records.append({"name":name, "bytes":path.stat().st_size, "sha256":sha(path)})
    (HERE/"checkpoint.json").write_text(json.dumps({"repository":"amazon/chronos-2", "revision":revision,
        "license":"Apache-2.0", "files":records}, indent=2))
    print("BOOTSTRAP_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
