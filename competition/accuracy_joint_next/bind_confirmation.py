"""Bind the exact previously frozen seed-42 upstream recipes without selection."""
import copy
from pathlib import Path
import joint
b=joint.b;ROOT=joint.ROOT;PARENT=joint.PARENT
assert (ROOT/'runs/frozen.json').exists()
items=copy.deepcopy(b.read(ROOT/'dev_binding.json')['candidates'])
for item in items:
    name=item['upstream_candidate'];item['predictions']={}
    upstream=PARENT/('lstm_accuracy_next' if item['family']=='pure' else 'fusion_accuracy_next')
    assert item['upstream_frozen_sha256']==b.sha(upstream/'runs/frozen.json')
    for o in b.CONFIRM+[1728]:
        if item['family']=='pure':
            p=upstream/(f'runs/final/{name}/42/1728.npy' if o==1728 else f'runs/frozen_confirmation/{name}/{o}.npy')
        else:p=upstream/f'runs/confirmation/{name}/{o}.npy'
        assert p.exists(),p
        item['predictions'][str(o)]={'path':p.relative_to(PARENT).as_posix(),'sha256':b.sha(p)}
out=ROOT/'confirmation_packet.json';assert not out.exists()
b.write(out,{'candidates':items,'frozen_sha256':b.sha(ROOT/'runs/frozen.json')})
print('Bound fixed seed42 recipes',out)
