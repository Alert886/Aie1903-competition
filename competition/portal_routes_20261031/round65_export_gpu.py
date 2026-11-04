"""Generate formal origin=1728 prefix-only forecasts on RTX 5090 for R48/R60/R64 models."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import sys, json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

R48 = Path('/root/aie1903_round48')
R60 = Path('/root/aie1903_round60')
R64 = Path('/root/aie1903_round64')
TRAIN_CSV = Path('/root/aie1903_round34/train.csv')
O = 1728
H = 289
CELLS = 30


def sha_file(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def ensure_prefix_1728():
    dest = R48 / 'prefix_1728.csv'
    df = pd.read_csv(TRAIN_CSV)
    assert df.shape == (1728, 31)
    df.to_csv(dest, index=False)
    h = sha_file(dest)
    plan = json.loads((R48 / 'plan.json').read_text())
    if not any(x['origin'] == 1728 for x in plan['origins']):
        plan['origins'].append(dict(
            origin=1728, sha256=h,
            last_observed=str(df.iloc[-1, 0]),
            forecast_start='2024-12-06 23:50:00',
            forecast_end='2024-12-07 23:50:00',
            mature_origins=[336, 625, 1150, 1439],
        ))
        write(R48 / 'plan.json', plan)
    print('PREFIX_1728_READY', h, flush=True)


if __name__ == '__main__':
    ensure_prefix_1728()
