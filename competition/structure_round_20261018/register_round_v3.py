"""Bind one post-DEV TabICL-branch finite proposal before any new CONF result."""
from pathlib import Path
import hashlib,json,time
R=Path(__file__).resolve().parent;P=R.parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    out=R/'round_protocol_v3.json';assert not out.exists() and not (R/'global_frozen.json').exists()
    previous=R/'round_protocol_v2.json';p=read(previous)
    added=P/'tabicl_actual_four_20261018'
    proposal=read(added/'protocol.json')['proposal'];f=read(added/'runs/frozen.json')
    assert len(f['selected'])==1 and f['selected'][0]['name']==proposal['name']
    assert proposal['target']['eligible'] and proposal['published']['eligible']
    p['hybrid_protocol_sha256'][added.name]=sha(added/'protocol.json')
    for folder,digest in p['hybrid_protocol_sha256'].items():
        assert sha(P/folder/'protocol.json')==digest
        assert not (P/folder/'runs/confirmation.json').exists()
    p.update(created_unix=time.time(),previous_protocol_sha256=sha(previous),
        hybrid_DEV_scores_not_read=False,unread_new_confirmation=True,
        amendment='After completed DEV only, add exactly one finite already-computed TabICL-branch proposal under actual user retention, preferring five improved mean metrics. No refit, new model, or changed original freeze; original optimizer convergence/margin failure remains disclosed. All new CONF results are still unread. The shared raw_c576 tree expert requires no additional model family.',
        pure_seed_result_already_known='Three-seed fixed pure LSTM candidate failed DEV; empty freeze; no CONF.')
    out.write_text(json.dumps(p,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('ROUND_V3_REGISTERED',sha(out))
if __name__=='__main__':main()
