"""Isolated Chronos dependencies and public checkpoint; never modifies training env."""
from pathlib import Path
import sys,sysconfig,subprocess,json,hashlib
ROOT=Path(__file__).resolve().parent
def main():
    env=ROOT/'.venv';target=env/'bin/python'
    if not target.exists():subprocess.run([sys.executable,'-m','venv',str(env)],check=True)
    library=subprocess.check_output([str(target),'-c','import sysconfig; print(sysconfig.get_paths()["purelib"])'],text=True).strip()
    # Reuse existing large immutable Torch/CUDA packages; install overrides only here.
    (Path(library)/'existing_training_packages.pth').write_text(sysconfig.get_paths()['purelib']+'\n')
    subprocess.run([str(target),'-m','pip','install','chronos-forecasting==2.3.2','transformers==4.57.6','accelerate==1.15.0',
                    'huggingface-hub==0.36.2','safetensors==0.8.0','tokenizers==0.22.2','einops==0.8.2',
                    'numpy==2.4.1','pandas==2.3.3','torch==2.11.0+cu128'],check=True)
    child='''from pathlib import Path
import json,hashlib,importlib.metadata as m
from huggingface_hub import HfApi,snapshot_download
p=Path(__file__).resolve().parent
protocol=json.loads((p/'protocol.json').read_text()) if (p/'protocol.json').exists() else None
existing=json.loads((p/'checkpoint_manifest.json').read_text()) if (p/'checkpoint_manifest.json').exists() else None
revision=protocol['checkpoint']['revision'] if protocol else existing['revision'] if existing else HfApi(token=False).model_info('amazon/chronos-2').sha
folder=snapshot_download('amazon/chronos-2',revision=revision,local_dir=str(p/'checkpoint'),allow_patterns=['config.json','model.safetensors'],token=False)
files={name:hashlib.sha256((Path(folder)/name).read_bytes()).hexdigest() for name in ['config.json','model.safetensors']}
if protocol:assert files==protocol['checkpoint']['files']
out={'repository':'amazon/chronos-2','revision':revision,'files':files,'versions':{n:m.version(n) for n in ['torch','numpy','pandas','transformers','chronos-forecasting','huggingface-hub']}}
(p/'checkpoint_manifest.json').write_text(json.dumps(out,indent=2))
print('PUBLIC_CHECKPOINT_READY',revision,files)
'''
    script=ROOT/'download_checkpoint.py';script.write_text(child)
    subprocess.run([str(target),str(script)],check=True)
if __name__=='__main__':main()
