"""Record JSON-only implementation repair before completing development search."""
from pathlib import Path
import hashlib,json,time
root=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=root/'protocol.json';v=json.loads(p.read_text(encoding='utf-8'))
key='fusion_refine_20261018/refine.py'
assert not (root/'runs/frozen.json').exists()
assert not (root/'runs/development.json').exists()
assert v['source_sha256'][key]==sha(root/'revisions/before_json_bool_fix/refine.py')
v['amendments']=[dict(created_unix=time.time(),reason='First fit could not serialize numpy.bool_ eligibility flags. Convert them explicitly to Python bool; objective, data, constraints, matrix and selection unchanged. No completed DEV screen or CONF scoring before this repair.',old_source_sha256=v['source_sha256'][key],new_source_sha256=sha(root/'refine.py'),original_protocol_sha256=sha(root/'revisions/before_json_bool_fix/protocol.json'))]
v['source_sha256'][key]=sha(root/'refine.py')
p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
print('PROTOCOL',sha(p))
