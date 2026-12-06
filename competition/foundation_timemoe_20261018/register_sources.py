"""One-time binding after source review and before model loading/scoring."""
from pathlib import Path
import sys,time
sys.dont_write_bytecode=True
import run_timemoe as r
def main():
    assert not (r.ROOT/'source_registration.json').exists()
    assert r.read(r.ROOT/'runs/pre_inference_audit.json')['passed']
    own=['register.py','research_sources.py','download_public.py','run_timemoe.py','fit_timemoe.py','cpu_checks.py','register_sources.py']
    paths=[r.ROOT/n for n in own]+[r.PROJECT/n for n in ['innovation_20261018/common.py','lstm_scratch/lstm_lab/core.py','branch_transfer_20261018/branch.py','foundation_gate_20261018/runs/frozen.json']]
    for p in r.ROOT.glob('*.py'):
        if p.name!='remote_session.py':compile(p.read_text(encoding='utf-8'),str(p),'exec')
    inp=[r.PROJECT/f'{folder}/{o}.npy' for folder in [r.read(r.ROOT/'protocol.json')['objective_reference'],r.read(r.ROOT/'protocol.json')['published_anchor']] for o in r.c.DEV]
    r.write(r.ROOT/'source_registration.json',dict(created_unix=time.time(),protocol_sha256=r.c.sha(r.ROOT/'protocol.json'),download_receipt_sha256=r.c.sha(r.ROOT/'download_receipt.json'),pre_inference_audit_sha256=r.c.sha(r.ROOT/'runs/pre_inference_audit.json'),layout_amendment_sha256=r.c.sha(r.ROOT/'layout_amendment.json'),
        source_sha256={p.relative_to(r.PROJECT).as_posix():r.c.sha(p) for p in paths},development_input_sha256={p.relative_to(r.PROJECT).as_posix():r.c.sha(p) for p in inp},
        custom_code_review='Pinned three Python modules per model identical across sizes; only torch/transformers/math/warnings/typing and local relative imports. Optional flash-attn path is disabled; eager attention selected. MoE top2/8 expert index_add_; strict deterministic remains enabled. Generation returns context+289 with heads64/32/8/1, never future truth. No file/network/exec calls in inference custom code.',
        environment_reused_read_only=True,all_new_source_compiled=True,CONF_not_read=True))
    print('SOURCE_REGISTERED',r.c.sha(r.ROOT/'source_registration.json'),flush=True)
if __name__=='__main__':main()
