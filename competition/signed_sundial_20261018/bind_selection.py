"""Explicit recommendation order, registered before any verification/search scores."""
from pathlib import Path
import sys,time
sys.dont_write_bytecode=True
import support as r
def main():
    assert not (r.ROOT/'runs/development.json').exists() and not (r.ROOT/'runs/verification.json').exists()
    r.c.write_json(r.ROOT/'selection_addendum.json',dict(created_unix=time.time(),protocol_sha256=r.c.sha(r.ROOT/'protocol.json'),source_registration_sha256=r.c.sha(r.ROOT/'source_registration.json'),
        recommendation='Use frozen DEV selected order. Recommend the first candidate in that order that passes the dual-reference ALL6 upgrade eligibility. Never rank the two by CONF/ALL gain, refit coefficients, or choose an unfrozen candidate after confirmation.',
        before_DEV_scoring=True,thresholds_unchanged=True))
    print('SELECTION_ORDER_BOUND',r.c.sha(r.ROOT/'selection_addendum.json'))
if __name__=='__main__':main()
