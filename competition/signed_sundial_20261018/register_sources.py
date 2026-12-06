"""Lock code after static compilation and before scoring."""
from pathlib import Path
import sys,time
sys.dont_write_bytecode=True
import support as r
def main():
    assert not (r.ROOT/'source_registration.json').exists();paths=[r.ROOT/n for n in ['register.py','build_source.py','support.py','signed.py','register_sources.py']]+[r.P/n for n in ['innovation_20261018/common.py','branch_transfer_20261018/branch.py','lstm_scratch/lstm_lab/core.py']]
    for p in r.ROOT.glob('*.py'):compile(p.read_text(encoding='utf-8'),str(p),'exec')
    r.c.write_json(r.ROOT/'source_registration.json',dict(created_unix=time.time(),protocol_sha256=r.c.sha(r.ROOT/'protocol.json'),source_sha256={p.relative_to(r.P).as_posix():r.c.sha(p) for p in paths},CONF_not_read=True))
    print('SOURCE_REGISTERED',r.c.sha(r.ROOT/'source_registration.json'),flush=True)
if __name__=='__main__':main()
