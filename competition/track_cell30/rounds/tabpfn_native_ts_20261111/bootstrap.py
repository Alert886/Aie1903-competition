"""Create a native-TS dependency overlay without replacing previous environments."""

import subprocess
import venv
from pathlib import Path


HERE = Path(__file__).resolve().parent


if __name__ == "__main__":
    env = HERE/"env"
    venv.EnvBuilder(with_pip=True, system_site_packages=True).create(env)
    site = env/"lib/python3.12/site-packages"
    (site/"existing_pfn_and_torch.pth").write_text(
        "/root/aie1903/tabpfn2_20261111/env/lib/python3.12/site-packages\n"
        "/opt/aie-train/lib/python3.12/site-packages\n", encoding="utf-8")
    python = str(env/"bin/python")
    subprocess.run([python, "-c", "import importlib.metadata as m; assert m.version('torch')=='2.14.1+cu130'; assert m.version('tabpfn')=='9.2.0';print('EXISTING_TORCH_PFN_VERIFIED')"], check=True)
    subprocess.run([python, "-m", "pip", "install", "--no-input", "--upgrade-strategy", "only-if-needed", "tabpfn-time-series==1.4.0"], check=True)
    print("SETUP_COMPLETE", flush=True)
