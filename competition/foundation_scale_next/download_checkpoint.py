from pathlib import Path
import json,hashlib,importlib.metadata as m
from huggingface_hub import HfApi,snapshot_download
p=Path(__file__).resolve().parent
revision=HfApi(token=False).model_info('amazon/chronos-2').sha
folder=snapshot_download('amazon/chronos-2',revision=revision,local_dir=str(p/'checkpoint'),allow_patterns=['config.json','model.safetensors'],token=False)
files={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(folder).iterdir() if f.is_file()}
out={'repository':'amazon/chronos-2','revision':revision,'files':files,'versions':{n:m.version(n) for n in ['torch','numpy','pandas','transformers','chronos-forecasting','huggingface-hub']}}
(p/'checkpoint_manifest.json').write_text(json.dumps(out,indent=2))
print('PUBLIC_CHECKPOINT_READY',revision,files)
