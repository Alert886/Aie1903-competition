"""Summarize completed strict-margin experiment; diagnostics cannot select models."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
import fit as f

def main():
    frozen=f.frozen();assert not frozen['selected']
    audit=f.read(f.ROOT/'runs/independent_audit.json');assert audit['passed']
    dev=f.read(f.ROOT/'runs/development.json');native=[];data=f.c.Data()
    for name in f.EXPERTS:
        pred={o:f.expert(name,o) for o in f.c.DEV}
        native.append(dict(name=name,target=f.report(pred,f.c.DEV,f.c.BASE),published=f.report(pred,f.c.DEV,f.G)))
    signal=[]
    for cfg in f.runtime.configs():
        for o in f.c.DEV:
            x,_,_=f.runtime.inputs(data.values,o,cfg)
            signal.append(dict(config=cfg['name'],origin=o,context=int(x.shape[1]),negative_fraction=float((x<0).mean()),
                input_std_median=float(np.median(np.std(x,axis=1))),not_used_for_selection=True))
    actual=[r for r in dev['candidates'] if r['target']['eligible'] and r['published']['eligible']]
    out=dict(status='completed_empty_strict_freeze',selected=[],experts=7,expert_fits=84,calibration_controls=6,
        best_DEV=max(dev['candidates'],key=lambda r:r['published']['mean_gain_percent']),native_DEV=native,input_diagnostics=signal,
        actual_four_proposals=[dict(name=r['name'],published_gain=r['published']['mean_gain_percent'],optimizer_success=r['optimizer_success'],minimum_slack=r['minimum_slack']) for r in actual],
        distinction='Original registered .9999 protected-margin optimizer did not produce a converged feasible candidate. A separate difference_actual_four experiment freezes the one existing bounded proposal meeting actual user metrics, without changing this empty strict freeze.',
        model_verification=f.read(f.ROOT/'runs/model_verification_dev.json'),environment=f.read(f.ROOT/'environment_dev.json'),
        protocol_sha256=f.c.sha(f.ROOT/'protocol.json'),registration_sha256=f.c.sha(f.ROOT/'source_registration.json'),
        audit_sha256=f.c.sha(f.ROOT/'runs/independent_audit.json'),frozen_sha256=f.c.sha(f.ROOT/'runs/frozen.json'),source_sha256=f.c.sha(__file__),
        historical_exploratory=True,independent_blind_validation=False,CONF_evaluated=False,default_changed=False)
    f.write(f.ROOT/'delivery_summary.json',out)
    print('DIFFERENCE_SUMMARY',[(r['name'],round(r['published']['mean_gain_percent'],4)) for r in native])

if __name__=='__main__':main()
