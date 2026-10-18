"""Supplementary numerical check: smaller step avoids crossing an absolute-loss kink."""
import time
from pathlib import Path
import numpy as np
import experiment as e

def main():
    e.verify()
    e.write(e.R/'check_protocol_v2.json',dict(created_unix=time.time(),
        original_protocol_sha256=e.sha(e.R/'protocol.json'),source_sha256=e.sha(Path(__file__)),
        original_failure='Fixed central difference step1e-6 crosses absolute-loss kinks; first error1.4216914931652443e-5 exceeds1e-5. No fitting or new candidate scores read.',
        numerical_diagnostic='Steps1e-6,1e-7,1e-8 checked on all18 development Jacobians;1e-7 maximum3.298336448637092e-6. Register fixed1e-7 for all cases; unchanged1e-5 threshold,model,loss,optimizer,candidates and gates.',
        finite_difference_step=1e-7,relative_tolerance=1e-5,CONF_labels_read=False))
    rng=np.random.default_rng(42);h=np.exp(rng.normal(5,.3,(289,5)))
    identity=e.shape_delta(h,h,'ecdf_absolute');assert abs(identity).max()<1e-10
    tied=np.round(h/10)*10
    for mode in ['ecdf_absolute','ecdf_anchored','iqr_anchored']:
        assert np.all(e.shape_delta(h,np.ones_like(h)*100,mode)==0)
        dd=e.shape_delta(h,tied,mode)
        for c in range(5):
            for value in np.unique(tied[:,c]):
                assert np.ptp(dd[tied[:,c]==value,c])<1e-12
            ordered=np.argsort(tied[:,c]); mapped=tied[:,c]+dd[:,c]
            assert np.all(np.diff(mapped[ordered])>=-1e-10)
        assert np.all(e.shape_delta(np.zeros_like(h),np.zeros_like(h),mode)==0)
    a=e.values();cases=[];eps=1e-7
    for o in e.DEV:
        g=e.load_ref(e.G,o);altered=a.copy();altered[o:]=rng.lognormal(10,3,altered[o:].shape)
        for cfg in e.CONFIGS:
            dd=e.delta_for(a,o,g,cfg)
            assert np.array_equal(dd,e.delta_for(altered,o,g,cfg))
            assert np.array_equal(dd,e.delta_for(a[:o],o,g,cfg))
            assert np.all(dd>=-.5*g-1e-9) and np.all(dd<=.5*g+1e-9)
            y=a[o:o+289];x=np.array([.123,.00123]);_,jac=e.loss_jac(y,g,dd,x)
            numeric=np.column_stack([(e.loss_jac(y,g,dd,x+np.eye(2)[i]*eps)[0]-
                                      e.loss_jac(y,g,dd,x-np.eye(2)[i]*eps)[0])/(2*eps) for i in range(2)])
            relative=float(np.max(abs(jac-numeric)/np.maximum(abs(jac),1)))
            assert relative<1e-5,relative
            cases.append(dict(origin=o,config=cfg['name'],future_mutation_max_abs=0,
                              truncated_prefix_max_abs=0,jacobian_relative_max=relative))
    e.write(e.R/'cpu_checks.json',dict(check_protocol_v2_sha256=e.sha(e.R/'check_protocol_v2.json'),
        cases=cases,synthetic_identity_max_abs=float(abs(identity).max()),
        ties_constant_zero_monotonic_tests=True,CONF_labels_read=False))
    print('PASS',len(cases),'cases; derivative max',max(c['jacobian_relative_max'] for c in cases))

if __name__=='__main__':main()
