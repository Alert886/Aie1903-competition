"""DEV-only, explicitly unattainable aggregate oracle diagnostics; no fitting."""
from pathlib import Path
import sys, json, hashlib
sys.dont_write_bytecode = True
import numpy as np
ROOT = Path(__file__).resolve().parent
P = ROOT.parent
sys.path.insert(0, str(P / 'mechanism_round_20261020'))
import evaluation as ev

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write(path, obj):
    assert not path.exists(), path
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def innovation_weights(values, origin):
    prefix=np.ascontiguousarray(values[:origin], dtype=np.float64)
    assert prefix.shape[0]>=576 and prefix.shape[1]==217
    # Complete daily increments only, each endpoint strictly before origin.
    start=max(288, origin-576)
    inc=prefix[start:origin]-prefix[start-288:origin-288]
    v=np.mean(inc*inc, axis=0)+1.0
    return v/v.sum()

def main():
    protocol=dict(status='registered_before_DEV_diagnostic', origins=ev.DEV,
        reference=str(ev.BASE.relative_to(P)), source_sha256=sha(__file__),
        label_use='Oracle true future total only for diagnostic; never input to an executable candidate.',
        directions=['forecast_proportional_oracle','seasonal_innovation_variance_oracle'],
        alpha=[0.01, 1.0], per_cell_direction_cap='.5 * current forecast',
        objective='Assess error direction only; no predicted gain or usable forecasting result.',
        previous_evidence='20261018 perfect-total proportional oracle damaged MAPE; do not repeat hard coherence assumption.')
    write(ROOT/'diagnostic_fixed_protocol.json', protocol)
    data=ev.Data(); results={}
    for name in protocol['directions']:
        for a in protocol['alpha']:
            pred={}; details=[]
            for o in ev.DEV:
                g=ev.load(ev.BASE/f'{o}.npy'); y=data.values[o:o+289]
                gap=y.sum(1)-g.sum(1)
                if name.startswith('forecast_'):
                    weights=g/np.maximum(g.sum(1, keepdims=True),1.)
                else:
                    weights=innovation_weights(data.values,o)[None,:]
                    poisoned=data.values.copy();poisoned[o:]=1e12
                    assert np.array_equal(weights,innovation_weights(poisoned,o)[None,:])
                    assert np.array_equal(weights,innovation_weights(data.values[:o],o)[None,:])
                raw=gap[:,None]*weights
                d=np.clip(raw,-.5*g,.5*g)
                pred[o]=g+a*d
                e=y-g
                details.append(dict(origin=o, clipped_fraction=float(np.mean(raw!=d)),
                    signed_total_error_mean=float(gap.mean()),
                    equal_cross_section_component_squared_fraction=float(np.sum(e.mean(1)**2)*217/np.sum(e**2))))
            results[f'{name}_alpha{a}']=dict(oracle=True, unavailable_in_forecast=True,
                current=ev.evaluate(pred), details=details)
    write(ROOT/'diagnostics_development.json',dict(protocol_sha256=sha(ROOT/'diagnostic_fixed_protocol.json'),
        data=data.fingerprint,results=results, CONF_read=False, fitting_performed=False))
    for n,r in results.items():
        z=r['current'];print(n,z['mean_gain_percent'],z['metric_gain_percent'],z['fold_wins'])

if __name__=='__main__':main()
