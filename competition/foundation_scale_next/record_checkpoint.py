"""Keep the known model-file allowlist separate from unrelated directory entries."""
from pathlib import Path
import json,hashlib,time
p=Path(__file__).resolve().parent
manifest=p/'checkpoint_manifest.json'
old=json.loads(manifest.read_text())
snapshot=p/'checkpoint_manifest_original.json'
if not snapshot.exists():snapshot.write_text(json.dumps(old,indent=2))
allowed=['config.json','model.safetensors']
out=dict(old);out['files']={n:hashlib.sha256((p/'checkpoint'/n).read_bytes()).hexdigest() for n in allowed}
unknown=[dict(name=f.name,size=f.stat().st_size,mtime=f.stat().st_mtime) for f in (p/'checkpoint').iterdir() if f.is_file() and f.name not in allowed]
(p/'unrelated_directory_entries.json').write_text(json.dumps(dict(entries=unknown,ignored=True,content_not_loaded=True,created_unix=time.time()),indent=2))
manifest.write_text(json.dumps(out,indent=2))
print('CHECKPOINT_ALLOWLIST',out['revision'],out['files'])
