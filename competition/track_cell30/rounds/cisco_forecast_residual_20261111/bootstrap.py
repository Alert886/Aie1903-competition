"""Install the fixed Cisco runtime without replacing the shared training environment."""

import argparse
import hashlib
import subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parent
ENV=HERE/"env311"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch-wheel",type=Path)
    args=parser.parse_args()
    python=ENV/"bin/python"
    if not python.exists():
        subprocess.run(["/root/.local/bin/uv","venv","--python","3.11","--seed",str(ENV)],check=True)
    if args.torch_wheel:
        assert hashlib.sha256(args.torch_wheel.read_bytes()).hexdigest()=="305a61f61f35f128579f299c5bd33d475f6a01c6307336139632e30856c4854d"
        subprocess.run([str(python),"-m","pip","install",str(args.torch_wheel)],check=True)
    else:
        subprocess.run([str(python),"-m","pip","install","torch==2.14.1","--index-url","https://download.pytorch.org/whl/cu130"],check=True)
    subprocess.run([str(python),"-c","import torch,sys;assert sys.version_info[:2]==(3,11);print('ISOLATED_TORCH',torch.__version__,torch.__file__)"],check=True)
    subprocess.run([str(python),"-m","pip","install","cisco-tsm==1.0.2"],check=True)
    subprocess.run([str(python),"-c","from cisco_tsm import CiscoTsmMR,TimesFmHparams,TimesFmCheckpoint;print('CISCO_IMPORT_OK')"],check=True)
    print("BOOTSTRAP_COMPLETE",flush=True)


if __name__=="__main__":main()
