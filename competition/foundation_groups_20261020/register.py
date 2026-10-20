"""Finite group intervention and matched-size controls, before new scores."""
import time
import sys
import numpy as np
import common as c


def main():
    data = c.ev.Data()
    checks = []
    for o in [576, *c.DEV, 1152, 1439, 1728]:
        poison = data.values.copy()
        poison[o:] = 1e15
        a, b, d = c.groups(data.values, o), c.groups(poison, o), c.groups(data.values[:o], o)
        np.testing.assert_array_equal(c.inputs(data.values, o), c.inputs(poison, o))
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
            np.testing.assert_array_equal(a[key], d[key])
        checks.append(dict(origin=o, future_poison_and_prefix_exact=True,
                           group_sizes={key: np.bincount(a[key]).tolist() for key in c.ELIGIBLE}))
    c.write(c.ROOT / "protocol.json", dict(
        created_unix=time.time(), data=data.fingerprint,
        reference=c.ev.BASE.relative_to(c.P).as_posix(),
        baseline_registration_sha256=c.sha(c.ev.R / "baseline_registration.json"),
        development=c.DEV, confirmation=c.CONF, final=1728,
        context=576, horizon=289, seed=42,
        native_methods=["joint", *c.METHODS], eligible_methods=c.ELIGIBLE,
        fits=36, excluded_metrics=c.EXCLUDES,
        grouping="Ward Euclidean clustering of each cell's last576 log1p history centered and L2-normalized. cut_tree K4/16. Prefix-only, no geography inferred.",
        matched_control="Each Ward label array permuted across cells by numpy default_rng(42); exact same group sizes. Singleton and all-joint are additional controls.",
        intervention="Only series_ids changes. Same model/checkpoint/history/order/nine quantiles. Different IDs block variate attention per installed model.py. No weight changes.",
        checkpoint=dict(repository="Datadog/Toto-2.0-1B", revision="1604e1a5242884fb9848f88c4ced14f4dc62d9d3",
                        files={"config.json": "c8aa025e7155b78e01e257f79ec1cf610205b720007bc7369f7fc6acf2328eed",
                               "model.safetensors": "eabb9dfae622fdb2f19744a46f1e9c4e5ed6ee0d3c6cba7c227865d39974658f"}),
        model_source_sha256="62614814939484b05aac1423d6ebf09977543fda75a53e3dadb5a54f8ec6fdbf",
        runtime="toto-2==2.0.0 FP32 CUDA MATH SDPA TF32off deterministic; all-joint regenerated with the same path.",
        formula="g+alpha*clip(g/(g+1000000)*(qgroup-qjoint),-.5g,.5g)+cal*g. q=nonnegative median. alpha[0,.6], cal[-.005,.005], lower bound .695g.",
        objective="Mean DEV15 ratios vs latest baseline +.001alpha^2+.01cal^2. Calibration control same .01cal^2.",
        optimization="SLSQP analytic gradients maxiter300 ftol1e-11 zero start. 5 directions times6 protected mean subsets, plus6 calibration controls.",
        constraints="Each DEV foldmetric<=1.02, protected mean metrics<=1. Finite bounded feasible coefficients tolerance1e-8; optimizer status recorded.",
        acceptance=">=4 actual mean metrics improve, >=2/3 DEV windows improve, aggregate improves, eachfoldmetric<=1.02+1e-8.",
        selection="Only Ward methods. Five mean metric wins first, gain rounded7 descending, coefficient norm ascending, name. <=2 distinct. Controls only diagnose mechanism, cannot be promoted posthoc.",
        confirmation_rule="Freeze all rows first. Parent global registration precedes CONF scoring. First eligible frozen order on ALL, no retuning.",
        causal_tests="Native actual future poison, truncated inputs, label permutation invariance, outside-group intervention and independent checkpoint reload. h288 is model output, no seasonal target lookup.",
        research_status="Adaptive exploration after RACE DEV failure and many earlier overlapping historical windows; not an untouched test.",
        sources=[dict(url="https://github.com/DataDog/toto", role="Frozen model's variate attention; independent history-based grouping experiment.")]))
    sources = [c.ROOT / name for name in ["common.py", "register.py", "native.py", "fit.py"]]
    sources += [c.ev.R / "evaluation.py", c.ev.R / "baseline_registration.json",
                c.P / "lstm_scratch/lstm_lab/core.py"]
    c.write(c.ROOT / "source_registration.json", dict(
        protocol_sha256=c.sha(c.ROOT / "protocol.json"),
        sources={p.relative_to(c.P).as_posix(): c.sha(p) for p in sources}))
    c.write(c.ROOT / "cpu_checks.json", dict(passed=True, checks=checks, no_new_scores=True,
            source_registration_sha256=c.sha(c.ROOT / "source_registration.json")))
    c.write(c.ROOT / "environment_cpu.json", dict(python=sys.version, numpy=np.__version__,
                                                scipy=__import__("scipy").__version__))
    print("REGISTERED", c.sha(c.ROOT / "protocol.json"))


if __name__ == "__main__":
    main()
