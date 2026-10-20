"""Follow-up motivated by an observed random-partition control, explicitly exploratory."""
import time
import sys
import numpy as np
import common as c


def main():
    data = c.ev.Data()
    checks = []
    for o in [576, *c.DEV, 1152, 1439, 1728]:
        poisoned = data.values.copy()
        poisoned[o:] = 1e15
        before = c.groups(data.values, o)
        after = c.groups(poisoned, o)
        prefix = c.groups(data.values[:o], o)
        ward = c.prior.groups(data.values, o)["ward4"]
        for name in c.NATIVE_METHODS:
            np.testing.assert_array_equal(before[name], after[name])
            np.testing.assert_array_equal(before[name], prefix[name])
            sizes = np.bincount(before[name])
            if name.startswith("matched"):
                np.testing.assert_array_equal(sizes, np.bincount(ward))
            else:
                assert sizes.max()-sizes.min() == 1
        checks.append(dict(origin=o, future_poison_exact=True, prefix_exact=True, group_sizes_verified=True))
    c.prior.guard()
    spec = dict(
        created_unix=time.time(), data=data.fingerprint,
        reference=c.ev.BASE.relative_to(c.P).as_posix(),
        goal_reference="accuracy_seed_next/runs/objective_blend/equal_average",
        goal_clarification_sha256=c.sha(c.ev.R/"goal_clarification.json"),
        goal="Cumulative1% vs old reference; require incremental current4means/majority/windows/2% protection.",
        observed_before_registration="Ward4/16 direction failed. The matched-size random4 control gained .074896% onDEV with4metric means. This new bagging hypothesis follows that observed result; no CONF evaluated.",
        development=c.DEV, confirmation=c.CONF, final=1728, context=576, horizon=289,
        seed=42, grouping_seeds=c.SEEDS, methods=c.METHODS, fits=18,
        grouping="Two fixed families: Ward4 cluster sizes with independently permuted membership, and balanced4groups of sizes55/54/54/54. Three seeds42,1903,2026 all equally averaged.",
        averaging="Nonnegative native median projected per seed, then arithmetic mean. No per-cell or per-fold seed selection.",
        innovation_scope="Independent randomized-channel-interaction adaptation of frozen Toto; neither new random-subspace theory nor learned geographic groups. Tests whether random partitions reduce harmful interactions.",
        checkpoint=c.read(c.P/"foundation_groups_20261020/protocol.json")["checkpoint"],
        model_source_sha256="62614814939484b05aac1423d6ebf09977543fda75a53e3dadb5a54f8ec6fdbf",
        runtime="Same FP32 deterministic MATH SDPA and input layout as grouping experiment. Fresh joint native matched to new native generation.",
        formula="g+alpha*clip(g/(g+1000000)*(mean(qpartition)-qjoint),-.5g,.5g)+cal*g. alpha[0,.6], cal+/- .005.",
        objective="Mean DEV15 ratios vs current +.001alpha^2+.01cal^2. Final goal always recomputed directly vs old target, never added gains.",
        constraints="Each current foldmetric<=1.02; six protected mean subsets(all5 or each4). Tolerance1e-8. At least4 actual improved means, majorityDEV windows, meanimprovement.",
        selection="<=2 distinct;5means first, currentmean gain rounded7 descending, squaredcoefficient norm, name. Source hash freezes precede scoring; global parent freeze precedes CONF.",
        controls="Prior single-seed randomized partitions and Ward controls stay as previously observed diagnostic references. Six identical pure-calibration fits. No extra single-seed selection.",
        tests="Native future poison, prefix truncation, group label renaming, outside-group intervention, checkpoint reload. Bothpartitionfamilies3seeds are always used.",
        exposure="All six historical windows repeatedly exposed/overlap. Adaptive research, not blind.",
        source="https://github.com/DataDog/toto")
    c.write(c.ROOT/"protocol.json", spec)
    files=[c.ROOT/n for n in ["common.py","register.py","native.py","fit.py"]]
    files += [c.P/"foundation_groups_20261020/common.py", c.ev.R/"evaluation.py",
              c.ev.R/"baseline_registration.json", c.ev.R/"goal_clarification.json",
              c.P/"lstm_scratch/lstm_lab/core.py"]
    c.write(c.ROOT/"source_registration.json", dict(protocol_sha256=c.sha(c.ROOT/"protocol.json"),
            sources={p.relative_to(c.P).as_posix():c.sha(p) for p in files}))
    c.write(c.ROOT/"cpu_checks.json", dict(passed=True, checks=checks, no_new_scores=True))
    c.write(c.ROOT/"environment_cpu.json", dict(python=sys.version,numpy=np.__version__,
                                                scipy=__import__("scipy").__version__))
    print("SUBSPACE_REGISTERED",c.sha(c.ROOT/"protocol.json"))


if __name__ == "__main__":
    main()
