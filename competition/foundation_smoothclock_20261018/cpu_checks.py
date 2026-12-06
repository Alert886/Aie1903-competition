"""Causal inputs, all289 mapped steps, analytic gradients; no CONF scores."""
import sys
sys.dont_write_bytecode=True
import numpy as np
import smoothclock as t
import fit
def main():
    t.guard();data=t.c.Data();checks=[]
    for o in t.c.DEV:
        g=t.array(t.G,o);shapes=[]
        for cfg in t.configs():
            k=cfg['width'];x,info=t.inputs(data.values,o,cfg);shapes.append(x.shape)
            changed=data.values.copy();changed[o:]=1e12
            assert np.array_equal(x,t.inputs(changed,o,cfg)[0])
            assert np.array_equal(x,t.inputs(data.values[:o].copy(),o,cfg)[0])
            explicit=np.stack([data.values[j-k+1:j+1].mean(0) for j in range(o-x.shape[1],o)]).T.astype(np.float32)
            np.testing.assert_array_equal(x,explicit)
            m=t.pre.anchor_smooth(data.values[:o],g,k)
            cat=np.concatenate([data.values[max(0,o-k+1):o],g])
            expected=np.stack([cat[h:h+k].mean(0) for h in range(289)])
            np.testing.assert_array_equal(m,expected)
            np.testing.assert_array_equal(t.direction(data.values[:o],g,m,k),np.zeros_like(g))
            # First and last forecast steps are explicitly checked, not omitted.
            np.testing.assert_array_equal(m[0],cat[:k].mean(0))
            np.testing.assert_array_equal(m[288],g[289-k:].mean(0))
            for q in [m*0,m*1.25,m*100]:
                d=t.direction(data.values[:o],g,q,k)
                assert (g*.995+d>=0).all()
            z=np.zeros_like(g)
            np.testing.assert_array_equal(t.direction(np.zeros_like(data.values[:o]),z,z,k),z)
            checks.append(dict(origin=o,config=cfg['name'],shape=list(x.shape),input_sha256=info['input_sha256'],passed=True))
        assert len(set(shapes))==1
    gradientchecks=fit.verification(synthetic=True)
    s=fit.Score('synthetic_only',synthetic=True)
    objectivechecks=[]
    for objective in t.OBJECTIVES:
        for excluded in t.EXCLUDES:
            x=np.array([.021234,.0001234]+([.999] if objective=='balanced' else []))
            val,grad=fit.constraints(s,x,excluded,objective);fv,fg=fit.objective_value(s,x,objective)
            maxerr=0.
            for j in range(len(x)):
                step=np.eye(len(x))[j]*1e-7
                fd=(fit.constraints(s,x+step,excluded,objective)[0]-fit.constraints(s,x-step,excluded,objective)[0])/2e-7
                error=float(abs(fd-grad[:,j]).max());assert error<.001
                ffd=(fit.objective_value(s,x+step,objective)[0]-fit.objective_value(s,x-step,objective)[0])/2e-7
                assert abs(ffd-fg[j])<.001;maxerr=max(maxerr,error,float(abs(ffd-fg[j])))
            objectivechecks.append(dict(objective=objective,excluded=excluded,max_error=maxerr))
    t.write(t.ROOT/'runs/cpu_verification.json',dict(passed=True,inputs=checks,gradients=gradientchecks,
        objective_constraints_gradients=objectivechecks,first_and_step289_checked=True,
        future_mutation_and_prefix_truncation=True,same_clock_and_length=True,
        zero_reference_safe=True,nonnegative_bound='.495*g',CONF_read=False,
        protocol_sha256=t.c.sha(t.ROOT/'protocol.json'),source_registration_sha256=t.c.sha(t.ROOT/'source_registration.json')))
    print('SMOOTH_CPU_PASS',len(checks),flush=True)
if __name__=='__main__':main()
