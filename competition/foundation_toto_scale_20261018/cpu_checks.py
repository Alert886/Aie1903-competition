"""Pre-inference source/input/nonnegativity checks without any new model outputs."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
import run_scale as run
import fit_scale as fit
def main():
    p,reg=run.guard(False);data=run.c.Data();checks=[]
    for o in run.c.DEV:
        x,scale=run.old_input_check(data.values,o);assert x.shape==(217,576)
        changed=data.values.copy();changed[o:]=1e12;a=run.inputs(changed,o)
        assert np.array_equal(x,a[0]) and np.array_equal(scale,a[1])
        checks.append(dict(origin=o,context_shape=list(x.shape),earliest_input_index=o-576,last_input_index=o-1,first_forecast_index=o,step289_index=o+288,input_identical_to_1B=True,future_mutation_input_exact=True))
    b=np.array([0.,1.,3e5,1e6,1e9]);small=np.array([1e12,1e12,0.,1e12,0.]);big=np.array([0.,0.,1e12,0.,1e12])
    pub=(1+fit.OLD_CAL)*b+fit.MEDIAN_WEIGHT*b/(b+1e6)*(small-b)
    d=fit.direction(pub,b,small,big,'component_replace');swap=(1+fit.OLD_CAL)*b+fit.MEDIAN_WEIGHT*b/(b+1e6)*(big-b)
    assert np.allclose(pub+d,swap,rtol=1e-12,atol=1e-4)
    boundary_checks=[]
    for alpha in [0.,.5,.995,1.]:
        for cal in [-.005,0.,.005]:
            if alpha<=1+cal:
                result=pub+alpha*d+cal*pub;assert (result>=0).all()
                boundary_checks.append(dict(alpha=alpha,cal=cal,nonnegative=True))
    d2=fit.direction(pub,b,small,big,'independent')
    for w in [0.,.6]:
        for cal in [-.005,.005]:assert (pub+w*d2+cal*pub>=0).all()
    run.write(run.ROOT/'runs/pre_inference_audit.json',dict(passed=True,protocol_sha256=run.c.sha(run.ROOT/'protocol.json'),source_registration_sha256=run.c.sha(run.ROOT/'source_registration.json'),audit_source_sha256=run.c.sha(__file__),
        checks=checks,extreme_component_nonnegativity_checks=boundary_checks,independent_nonnegative_extremes=True,no_new_model_forecasts_read=True,no_GPU=True,CONF_read=False))
    print('PRE_INFERENCE_CPU_CHECKS_PASS',flush=True)
if __name__=='__main__':main()
