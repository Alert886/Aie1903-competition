"""Compile all new source then lock source and DEV input hashes before smoke/DEV."""
from pathlib import Path
import sys,json,time
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'innovation_20261018'))
import common as c
def main():
    assert not (ROOT/'source_registration.json').exists()
    for path in ROOT.glob('*.py'):compile(path.read_text(encoding='utf-8'),str(path),'exec')
    p=json.loads((ROOT/'protocol.json').read_text());receipt=json.loads((ROOT/'download_receipt.json').read_text());assert receipt['protocol_sha256']==json.loads((ROOT/'median_compat_amendment.json').read_text())['previous_protocol_sha256']
    local=['register.py','register_sources.py','run_sundial.py','fit_sundial.py','cpu_checks.py','bootstrap_runtime.py','download_public.py','deterministic_median.py']
    paths=[ROOT/x for x in local]+[PROJECT/x for x in ['innovation_20261018/common.py','lstm_scratch/lstm_lab/core.py','branch_transfer_20261018/branch.py','foundation_gate_20261018/runs/frozen.json']]
    G=PROJECT/p['published_anchor']
    c.write_json(ROOT/'source_registration.json',dict(created_unix=time.time(),protocol_sha256=c.sha(ROOT/'protocol.json'),download_receipt_sha256=c.sha(ROOT/'download_receipt.json'),source_sha256={x.relative_to(PROJECT).as_posix():c.sha(x) for x in paths},development_input_sha256={x.relative_to(PROJECT).as_posix():c.sha(x) for o in c.DEV for x in [c.BASE/f'{o}.npy',G/f'{o}.npy']},custom_code_reviewed_files=p['model']['reviewed_source_sha256'],custom_code_scope='Only torch/transformers/math/warnings/typing imports and local relative classes. Fixed source verified before local-only loading.',all_new_source_compiled=True,CONF_not_read=True))
    print('SOURCE_REGISTERED',c.sha(ROOT/'source_registration.json'),flush=True)
if __name__=='__main__':main()
