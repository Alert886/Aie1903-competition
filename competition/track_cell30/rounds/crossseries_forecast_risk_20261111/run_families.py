"""Run the two fixed backbone banks sequentially on the shared GPU."""

import os
import subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parent
RECIPES=[("chronos","/root/aie1903/aggregate_gls_20261111/env/bin/python","/root/aie1903/aggregate_gls_20261111/weights"),
         ("cisco","/root/aie1903/cisco_forecast_20261111/env311/bin/python","/root/aie1903/cisco_forecast_20261111/weights")]

if __name__=="__main__":
    environment=dict(os.environ,HF_HUB_OFFLINE="1",DO_NOT_TRACK="1",WANDB_MODE="disabled",WANDB_DISABLED="true")
    for family,python,weights in RECIPES:
        subprocess.run([python,"-u",str(HERE/"run_bank.py"),family,"--weights",weights],check=True,env=environment)
    print("ALL_FAMILIES_COMPLETE",flush=True)
