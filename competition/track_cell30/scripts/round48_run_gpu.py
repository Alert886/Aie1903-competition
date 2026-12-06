import os,sys,subprocess,json,time
from pathlib import Path
root=Path(__file__).resolve().parent
tick=time.perf_counter()
for model,weights,deps in [
    ('timestral','/root/aie1903_round34/models/timestral','/root/aie1903_round34/deps'),
    ('t0gamma','/root/aie1903_round34/models/t0gamma','/root/aie1903_round34/deps'),
    ('timesfm','/root/aie1903_round41/models/timesfm-3','/root/aie1903_round41/deps'),
    ('chronos','/root/aie1903_round41/models/chronos-2','/root/aie1903_round41/deps')]:
    env=os.environ.copy();env['PYTHONPATH']=deps;env['HF_HUB_OFFLINE']='1'
    subprocess.run([sys.executable,'-u',str(root/'round48_foundation.py'),'--model',model,'--weights',weights],env=env,check=True)
subprocess.run([sys.executable,'-u',str(root/'round48_neural.py')],check=True)
(root/'complete.json').write_text(json.dumps(dict(seconds=time.perf_counter()-tick,complete=True,automatic_submission=False)))
print('ALL COMPLETE',flush=True)
