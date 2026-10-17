"""Bind implementation and DEV-only inputs once, before any inference."""
from pathlib import Path
import sys,json,time,zipfile,hashlib
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'innovation_20261018'))
import common as c
def main():
    assert not (ROOT/'source_registration.json').exists()
    p=json.loads((ROOT/'protocol.json').read_text());receipt=json.loads((ROOT/'download_receipt.json').read_text());w=next(w for w in receipt['wheels'] if w['package']=='tfc-t0')
    git=ROOT/'vendor'/('tfc-t0-'+p['source_commit']);wheel=ROOT/'wheels'/w['filename'];assert c.sha(wheel)==w['sha256']
    with zipfile.ZipFile(wheel) as z:
        diffs=[];match=[]
        for name in z.namelist():
            if name.startswith('t0/') and name.endswith('.py'):
                same=(git/name).exists() and (git/name).read_bytes()==z.read(name)
                (match if same else diffs).append(name)
    # Official PyPI source must match pinned repository; stop rather than quietly mix versions.
    assert not diffs,diffs
    local=['register.py','register_sources.py','run_t0.py','fit_t0.py','cpu_checks.py','bootstrap_runtime.py','download_public.py']
    shared=['innovation_20261018/common.py','lstm_scratch/lstm_lab/core.py','branch_transfer_20261018/branch.py','foundation_gate_20261018/runs/frozen.json']
    paths=[ROOT/x for x in local]+[PROJECT/x for x in shared]
    G=PROJECT/p['published_anchor']
    c.write_json(ROOT/'source_registration.json',dict(created_unix=time.time(),protocol_sha256=c.sha(ROOT/'protocol.json'),download_receipt_sha256=c.sha(ROOT/'download_receipt.json'),source_sha256={x.relative_to(PROJECT).as_posix():c.sha(x) for x in paths},development_input_sha256={x.relative_to(PROJECT).as_posix():c.sha(x) for o in c.DEV for x in [c.BASE/f'{o}.npy',G/f'{o}.npy']},official_wheel_git_source_identical=match,CONF_not_read=True))
    print('SOURCE_REGISTERED',c.sha(ROOT/'source_registration.json'),flush=True)
if __name__=='__main__':main()
