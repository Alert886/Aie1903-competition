import os, sys, subprocess, json, time
from pathlib import Path

root = Path('/root/aie1903_round60')
tick = time.perf_counter()

for family, weights, deps in [
    ('timesfm', '/root/aie1903_round41/models/timesfm-3', '/root/aie1903_round41/deps'),
    ('chronos', '/root/aie1903_round41/models/chronos-2', '/root/aie1903_round41/deps'),
    ('t0gamma', '/root/aie1903_round34/models/t0gamma', '/root/aie1903_round34/deps'),
    ('timestral', '/root/aie1903_round34/models/timestral', '/root/aie1903_round34/deps'),
]:
    env = os.environ.copy()
    env['PYTHONPATH'] = deps
    env['HF_HUB_OFFLINE'] = '1'
    subprocess.run([sys.executable, '-u', str(root / 'round60_gpu_worker.py'), 'foundation', family, weights], env=env, check=True)

subprocess.run([sys.executable, '-u', str(root / 'round60_gpu_worker.py'), 'neural'], check=True)
(root / 'complete.json').write_text(json.dumps(dict(seconds=time.perf_counter() - tick, complete=True, automatic_submission=False), indent=2))
print('ROUND60_GPU_ALL_COMPLETE', round(time.perf_counter() - tick, 2), flush=True)
