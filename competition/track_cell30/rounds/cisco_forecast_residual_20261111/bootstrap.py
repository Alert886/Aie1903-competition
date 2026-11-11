"""Install the fixed Cisco runtime without replacing the shared training environment."""

import subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parent
ENV=HERE/"env311"


def main():
    python=ENV/"bin/python"
    if not python.exists():
        subprocess.run(["/root/.local/bin/uv","venv","--python","3.11","--seed",str(ENV)],check=True)
    subprocess.run([str(python),"-m","pip","install","torch==2.14.1","--index-url","https://download.pytorch.org/whl/cu130"],check=True)
    subprocess.run([str(python),"-c","import torch,sys;assert sys.version_info[:2]==(3,11);print('ISOLATED_TORCH',torch.__version__,torch.__file__)"],check=True)
    subprocess.run([str(python),"-m","pip","install","cisco-tsm==1.0.2"],check=True)
    subprocess.run([str(python),"-c","from cisco_tsm import CiscoTsmMR,TimesFmHparams,TimesFmCheckpoint;print('CISCO_IMPORT_OK')"],check=True)
    print("BOOTSTRAP_COMPLETE",flush=True)


if __name__=="__main__":main()
