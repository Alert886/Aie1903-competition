"""Finite label-swap ensemble test; all prediction scores remain unread."""
import time
import sys
import numpy as np
import common as c


def main():
    data=c.ev.Data()
    checks=[]
    for o in c.DEV:
        groups,records=c.groups(data.values,o)
        poisoned=data.values.copy()
        poisoned[o:]=1e15
        alternate,_=c.groups(poisoned,o)
        prefix,_=c.groups(data.values[:o],o)
        original=c.prior.groups(data.values,o)["ward4"]
        for name,labels in groups.items():
            np.testing.assert_array_equal(labels,alternate[name])
            np.testing.assert_array_equal(labels,prefix[name])
            np.testing.assert_array_equal(np.bincount(labels),np.bincount(original))
        checks.append(dict(origin=o,prefix_and_poison_exact=True,group_sizes_exact=True,optimization=records))
    # Swap delta identity is checked against the complete pair objective in rearrange.
    tiny=np.array([0,0,1,1,2,2])
    pair=(tiny[:,None]==tiny[None,:]).astype(np.int64);np.fill_diagonal(pair,0)
    for s in c.SEEDS:
        for greedy in [True,False]:
            c.rearrange(tiny,pair,s,greedy,50)
    c.write(c.ROOT/"protocol.json",dict(
        created_unix=time.time(),data=data.fingerprint,current=c.ev.BASE.relative_to(c.P).as_posix(),
        development=c.DEV,confirmation=c.CONF,final=1728,methods=c.METHODS,seeds=c.SEEDS,fit_count=18,
        motivation="Earlier uncertainty gates and spectral shrinkage had no accepted candidate. Try reducing repeated channel-pair interactions across views instead of weakening their outputs.",
        construction="Keep first matched partition42. For seeds1903,2026 start the original partition, propose2000 fixed random cross-group swaps; accept strictly negative change in repeated-pair objective with earlier views. Fixed seed+100000, no validation labels.",
        sham="Identical start, random proposal stream and2000attempts, accepts all cross-group swaps regardless of objective. Preserves same group sizes and three-view count.",
        geometry_scope="Combinatorial coverage proxy; reducing repeated input pairs is not a guarantee of independent errors, orthogonality, or improved forecasts.",
        formula="g+alpha*clip(.6*(clip(load*(newmean-joint),+/-.5B)-clip(load*(oldmean-joint),+/-.5B)),+/-.5g)+cal*g; three seeds equal mean",
        bounds={"alpha":[0,1],"cal":[-.005,.005]},
        objective="DEV15current mean ratios+.001alpha^2+.01cal^2;4/5 protected subsets and2%foldmetric cap",
        selection="Only complement eligible, max2,5means first then DEVgain rounded7 descending; must beat pure calibration. Sham controls attribution only.",
        checkpoint=c.read(c.P/"foundation_groups_20261020/protocol.json")["checkpoint"],
        model_source_sha256="62614814939484b05aac1423d6ebf09977543fda75a53e3dadb5a54f8ec6fdbf",
        gpu="FP32 deterministic MATH SDPA, exact prior preprocessing. Twelve new DEV natives, original first member/joint reused by hash.",
        historical_exploration=True,blind_test=False,
        references=["https://www.jmlr.org/papers/v6/brown05a.html",
                    "https://proceedings.neurips.cc/paper/2016/hash/53adaf494dc89ef7196d73636eb2451b-Abstract.html"],
        reference_scope="Diversity motivation only; independently designed channel-label swapping, not NCL or Orthogonal Random Features replication."))
    paths=[c.ROOT/n for n in ["common.py","register.py","native.py","fit.py"]]
    paths += [c.ev.R/"evaluation.py",c.ev.R/"baseline_registration.json",
              c.P/"lstm_scratch/lstm_lab/core.py",c.P/"foundation_groups_20261020/common.py",
              c.OLD/"source_registration.json"]
    c.write(c.ROOT/"source_registration.json",dict(protocol_sha256=c.sha(c.ROOT/"protocol.json"),
          sources={p.relative_to(c.P).as_posix():c.sha(p) for p in paths}))
    c.write(c.ROOT/"cpu_checks.json",dict(passed=True,checks=checks,swap_delta_exact=True,no_new_CONF_scoring=True))
    c.write(c.ROOT/"environment_cpu.json",dict(python=sys.version,numpy=np.__version__,scipy=__import__("scipy").__version__))
    print("COMPLEMENT_REGISTERED",c.sha(c.ROOT/"protocol.json"))


if __name__=="__main__":
    main()
