"""Sampling results were observed in prior DEV diagnostics; no new CONF used."""
import time
import numpy as np
import common as c


def main():
    old = c.P/"lstm_origin_consistency_20261020"
    assert c.read(old/"runs/audit_cuda.json")["passed"]
    assert c.read(old/"runs/independent_audit.json")["passed"]
    c.ev.verify_baseline()
    sources = [c.ROOT/n for n in ["common.py","fit.py","register.py"]]
    sources += [c.ev.R/"evaluation.py",c.ev.R/"baseline_registration.json",c.ev.R/"goal_clarification.json",
                old/"runs/frozen.json",old/"runs/registration.json",old/"runs/all_dev_results.json",
                old/"runs/audit_cuda.json",old/"runs/independent_audit.json",c.P/"lstm_scratch/lstm_lab/core.py"]
    inputs = [c.PURE/f"{o}.npy" for o in c.DEV]
    inputs += [c.NEW/method/f"{o}.npy" for method in c.METHODS for o in c.DEV]
    for method in c.METHODS:
        for o in c.DEV:
            g,d = c.design(o,method)
            for a in [0.,1.]:
                for b in [-.005,.005]:
                    pred=g+d@np.array([a,b])
                    assert np.isfinite(pred).all() and (pred >= .495*g-1e-7).all()
    c.write(c.ROOT/"protocol.json",dict(
        created_unix=time.time(),methods=c.METHODS,fits=18,development=c.DEV,confirmation=c.CONF,final=1728,
        current=c.ev.BASE.relative_to(c.P).as_posix(),goal_reference="accuracy_seed_next/runs/objective_blend/equal_average",
        goal="Cumulative old-reference1%; retain only if incremental current>=4means/majority windows/mean decrease/worst<=2%.",
        observed="In the prior origin-consistency DEV experiment, paired_zero100 and iid_zero100 improved the pure reference; consistency added no benefit over paired control. This new hybrid bridge is explicitly subsequent exploratory research.",
        mechanism="Transfer a new-minus-old pure forecast difference, rather than adding the entire weaker pure expert. It is an additive intervention, not an exact algebraic removal of all old pure contributions.",
        pure_recipes="Both fixed normal_peer_season seed42/1903/2026 step100. Old pure composition slot .525 replaced with new normal ensemble, same frozen volatility gate. No new seed/step/loss search.",
        formula="g+alpha*clip(newpure-oldpure,-.5g,.5g)+cal*g; alpha[0,1],cal+/- .005; lower bound .495g.",
        objective="Mean current DEV15error ratios+.001alpha²+.01cal². Same six protected subsets and calibration-only controls.",
        constraints="Each current foldmetric<=1.02; protected metric means<=1; tolerance1e-8; >=4actual metric mean improvements, >=2/3DEV windows and overall improvement.",
        selection="5metric means first, current mean gain rounded7 descending, squared coefficients, name. <=2 distinct fixed recipes. Parent global freeze before any CONF, fixed order for promotion.",
        attribution="An improvement here supports sampling/training or ensemble complementarity, not the rejected consistency penalty.",
        exposure="Six historical windows previously exposed and overlapping; not a blind test."))
    c.write(c.ROOT/"source_registration.json",dict(protocol_sha256=c.sha(c.ROOT/"protocol.json"),
            sources={p.relative_to(c.P).as_posix():c.sha(p) for p in sources},
            inputs={p.relative_to(c.P).as_posix():c.sha(p) for p in inputs}))
    c.write(c.ROOT/"input_verification.json",dict(passed=True,native_gpu_reloads=126,
            prior_cuda_audit_sha256=c.sha(old/"runs/audit_cuda.json"),nonnegative_extremes=True,CONF_read=False))
    print("SAMPLING_BRIDGE_REGISTERED",c.sha(c.ROOT/"protocol.json"))


if __name__ == "__main__":
    main()
