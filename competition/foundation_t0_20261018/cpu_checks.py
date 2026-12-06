"""Pre-inference calendar, causal prefix and native output interface checks."""
from pathlib import Path
import sys,json
sys.dont_write_bytecode=True
import run_t0 as r
import numpy as np
def main():
    p,reg=r.guard(False);data=r.c.Data();checks=[]
    # Validate every possible origin's input boundary, without loading CONF predictions or scoring.
    for cfg in p['configs']:
        for o in r.c.DEV:
            x,cal=r.inputs(data.values,data.timestamps,o,cfg);changed=data.values.copy();changed[o:]=np.arange(changed[o:].size).reshape(changed[o:].shape)+9e11
            x2,cal2=r.inputs(changed,data.timestamps,o,cfg);assert np.array_equal(x,x2)
            assert np.array_equal(x,data.values[o-576:o].T.astype(np.float32))
            if cal is not None:
                assert np.array_equal(cal,cal2);assert np.allclose((cal*cal).sum(0),1,atol=1e-7)
                stamp=data.timestamps[o+288];angle=2*np.pi*(stamp.hour*60+stamp.minute)/1440
                assert np.allclose(cal[:,-1],[np.sin(angle),np.cos(angle)],atol=1e-7)
                assert np.allclose(cal[:,576],cal[:,864],atol=1e-7)
            checks.append(dict(config=cfg['name'],origin=o,context_shape=list(x.shape),future_values_ignored=True,step289_timestamp=str(data.timestamps[o+288]),calendar_shape=None if cal is None else list(cal.shape)))
    assert len(p['inference']['quantiles'])==21 and p['inference']['quantiles'][10]==.5
    r.write(r.ROOT/'runs/pre_inference_audit.json',dict(passed=True,checks=checks,protocol_sha256=r.c.sha(r.ROOT/'protocol.json'),source_registration_sha256=r.c.sha(r.ROOT/'source_registration.json'),CONF_predictions_read=False))
    print('CPU_INPUT_CHECKS_PASS')
if __name__=='__main__':main()
