"""Freeze the combined DEV order before either branch's new confirmation results."""
from pathlib import Path
import json,hashlib,time
R=Path(__file__).resolve().parent;P=R.parent

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    protocol=read(R/'round_protocol_v3.json');out=R/'global_frozen.json';assert not out.exists()
    rows=[];bindings={}
    for folder,digest in protocol['hybrid_protocol_sha256'].items():
        assert sha(P/folder/'protocol.json')==digest
        assert not (P/folder/'runs/confirmation.json').exists()
        path=P/folder/'runs/frozen.json';bindings[folder]=sha(path)
        for row in read(path)['selected']:
            assert row['eligible_for_freeze']
            rows.append(dict(folder=folder,name=row['name'],published_DEV=row['published'],target_DEV=row['target'],coefficients=row['coefficients']))
    rows.sort(key=lambda r:(r['published_DEV']['metric_wins']!=5,-round(r['target_DEV']['mean_gain_percent'],7),sum(x*x for x in r['coefficients']),r['folder']+'/'+r['name']))
    obj=dict(created_unix=time.time(),round_protocol_sha256=sha(R/'round_protocol_v3.json'),branch_frozen_sha256=bindings,ordered_candidates=rows,new_confirmation_read=False)
    out.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('GLOBAL_FROZEN',[(r['folder'],r['name']) for r in rows],sha(out))

if __name__=='__main__':main()
