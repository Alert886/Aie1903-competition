"""Register a bounded mechanism experiment before accessing new validation scores."""
import sys
import time
import numpy as np
import common as c


def main():
    c.ev.verify_baseline()
    checks=[]
    rng=np.random.default_rng(42)
    x=rng.normal(size=(289,217))
    for k in [12,24]:
        projected=c.lowpass(x,k)
        np.testing.assert_allclose(c.lowpass(projected,k),projected,atol=1e-14,rtol=0)
        np.testing.assert_allclose(c.lowpass(np.ones_like(x),k),1,atol=1e-14,rtol=0)
        checks.append(dict(cutoff=k,idempotent=True,constant_preserved=True))
    for o in c.DEV:
        for name in c.METHODS:
            g,d=c.design(o,name)
            assert d.shape==(289,217,2) and np.isfinite(d).all()
            assert (abs(d[...,0])<=.5*g).all()
            assert np.min(g+d[...,0]-.005*g)>=0
    protocol=dict(
        created_unix=time.time(),data=c.ev.Data().fingerprint,
        baseline=c.ev.BASE.relative_to(c.P).as_posix(),development=c.DEV,confirmation=c.CONF,final=1728,
        methods=c.MAIN,controls=c.CONTROLS,seeds=c.SEEDS,total_fits=48,
        hypothesis="Small corrections with high randomized-group disagreement may be unreliable; restricting their spectrum can suppress unstable short-scale variations.",
        variance_scope="3-group variance is only a disagreement proxy, not a calibrated confidence interval or independent posterior samples.",
        signal_gate="mean(delta)^2/[mean(delta)^2+sample_variance(delta)/3+(.02*loadshape_anchor)^2+1]",
        agreement_gate="abs(mean(sign(delta)))^2",
        spectral="Orthonormal DCT-II on all289 forecast points, retain DC+12 or DC+24 harmonics, reflect endpoints. Uses forecasts only, not future observations.",
        interaction="signal_dct12 applies the fixed signal gate before the DCT12 projection.",
        formula="g+alpha*clip(.6*(clip(load*target_delta,+/-.5B)-clip(load*old_delta,+/-.5B)),+/-.5g)+cal*g",
        load="B/(B+1e6), B=oldloadshape, g=currentmatched. Original clip and arithmetic order are reproduced exactly.",
        bounds={"alpha":[0,1],"cal":[-.005,.005]},
        fit="SLSQP300steps; meanDEV15current ratios +.001alpha^2+.01cal^2;six protected metric subsets;2%foldmetric cap",
        eligible=">=4means,majorityDEVwindows,positivegain,2%cap. Main must beat best accepted uniform-shrink or pure-calibration control; boost is diagnostic.",
        selection="max2distinct main,5means first then DEVgain rounded7 descending, coefficient norm, name; global parent freeze before confirmation",
        no_new_gpu_inference=True,no_external_training=True,history_repeatedly_exposed=True,blind_test=False,
        references=[
            {"url":"https://journals.ametsoc.org/view/journals/mwre/137/5/2009mwr2715.1.xml",
             "scope":"Ensemble reliability motivation; no claim our 3seed variance is calibrated."},
            {"url":"https://github.com/Master-PLC/FreDF",
             "scope":"Frequency-domain perspective; this is post-forecast DCT projection, not FreDF training."},
            {"url":"https://www.sciencedirect.com/science/article/pii/S0957417426023390",
             "scope":"Abstract-only related uncertainty-conditioned correction; full page403, not a replication."}])
    c.write(c.ROOT/"protocol.json",protocol)
    inputs={}
    for o in c.DEV:
        for folder in [c.ev.BASE,c.ANCHOR]:
            p=folder/f"{o}.npy";inputs[p.relative_to(c.P).as_posix()]=c.sha(p)
        for method in ["joint",*[f"matched_s{s}" for s in c.SEEDS]]:
            for suffix in [".npy",".json"]:
                p=c.OLD/f"runs/native/{method}/{o}{suffix}"
                inputs[p.relative_to(c.P).as_posix()]=c.sha(p)
    paths=[c.ROOT/n for n in ["common.py","register.py","fit.py"]]
    paths += [c.ev.R/"evaluation.py",c.ev.R/"baseline_registration.json",
              c.P/"lstm_scratch/lstm_lab/core.py",c.OLD/"source_registration.json"]
    c.write(c.ROOT/"source_registration.json",dict(protocol_sha256=c.sha(c.ROOT/"protocol.json"),
        sources={p.relative_to(c.P).as_posix():c.sha(p) for p in paths},development_inputs=inputs))
    c.write(c.ROOT/"cpu_checks.json",dict(passed=True,checks=checks,DEV_reconstruction_exact=True,
                                       no_new_CONF_scoring=True))
    c.write(c.ROOT/"environment.json",dict(python=sys.version,numpy=np.__version__,scipy=__import__("scipy").__version__))
    print("RELIABILITY_REGISTERED",c.sha(c.ROOT/"protocol.json"))


if __name__=="__main__":
    main()
