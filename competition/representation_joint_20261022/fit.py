"""Fixed disagreement/spectral mechanisms with matched shrinkage controls; DEV only."""
import time
import numpy as np
from scipy.optimize import minimize
import common as c


class Score:
    def __init__(self, method, control=False):
        pairs = [c.design(o, method, control) for o in c.DEV]
        y = np.stack([c.ev.Data().values[o:o+289] for o in c.DEV])
        self.raw_b = np.stack([x[0] for x in pairs])
        self.raw_d = np.stack([x[1] for x in pairs])
        self.k = self.raw_d.shape[-1]
        self.b = self.raw_b.reshape(3, -1)/1e6
        self.d = self.raw_d.reshape(3, -1, self.k)/1e6
        self.y = y.reshape(3, -1)/1e6
        self.n = self.y.shape[1]
        self.w = np.zeros((3, 4, self.n))
        self.w[:, 0] = 1/self.n
        self.w[:, 1] = 100/self.y/self.n
        for f in range(3):
            for j, cutoff in enumerate([.3, 1.]):
                mask = self.y[f] >= cutoff
                self.w[f, j+2, mask] = 100/self.y[f, mask]/mask.sum()
        self.ref = np.array([[c.ev.metrics(a, b)[k] for k in c.ev.KEYS] for a, b in zip(y, self.raw_b)])
        self.ref[:, :2] /= 1e6

    def calc(self, x):
        e = self.b + np.einsum("fnk,k->fn", self.d, x)-self.y
        rmse = np.sqrt(np.mean(e*e, axis=1))
        vals = np.einsum("fmn,fn->fm", self.w, abs(e))
        grad = np.einsum("fmn,fn,fnk->fmk", self.w, np.sign(e), self.d)
        rg = np.einsum("fn,fnk->fk", e, self.d)/self.n/rmse[:, None]
        values = np.column_stack([vals[:, 0], rmse, vals[:, 1:]])/self.ref
        jac = np.concatenate([grad[:, :1], rg[:, None], grad[:, 1:]], axis=1)/self.ref[..., None]
        return values, jac

    def predictions(self, x):
        return {o: self.raw_b[i] + self.raw_d[i] @ x for i, o in enumerate(c.DEV)}


def fit(method, excluded, control=False):
    s = Score(method, control)
    protected = [i for i in range(5) if i != excluded]
    lam = np.r_[np.full(s.k-1,.001),.01]
    def objective(x):
        v, j = s.calc(x)
        return v.mean()+np.sum(lam*x*x), j.mean((0, 1))+2*lam*x
    def constraints(x):
        v, j = s.calc(x)
        return np.r_[(1.02-v).ravel(), 1-v.mean(0)[protected], 1-x[:-1].sum()], np.vstack([-j.reshape(-1, s.k), -j.mean(0)[protected], np.r_[-np.ones(s.k-1),0.]])
    opt = minimize(lambda x: objective(x)[0], np.zeros(s.k), jac=lambda x: objective(x)[1],
                   method="SLSQP", bounds=[(0,1.)]*(s.k-1)+[(-.005,.005)],
                   constraints=[dict(type="ineq", fun=lambda x: constraints(x)[0], jac=lambda x: constraints(x)[1])],
                   options=dict(maxiter=300, ftol=1e-11))
    preds = s.predictions(opt.x)
    report = c.ev.evaluate(preds)
    np.testing.assert_allclose(s.calc(opt.x)[0], report["ratios"], rtol=0, atol=1e-11)
    bounded = bool(np.isfinite(opt.x).all() and abs(opt.x[-1]) <= .005+1e-12 and (opt.x[:-1]>=0).all() and opt.x[:-1].sum()<=1.+1e-12)
    feasible = bounded and constraints(opt.x)[0].min() >= -1e-8
    name = ("calibration" if control else method) + "_exclude_" + ("none" if excluded is None else c.ev.KEYS[excluded])
    folder = c.ROOT / "runs/development" / name
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for o, p in preds.items():
        path = folder / f"{o}.npy"
        assert not path.exists()
        np.save(path, p)
        paths[str(o)] = dict(path=path.relative_to(c.P).as_posix(), sha256=c.sha(path))
    row = dict(name=name, method=method, control=control, excluded=excluded, coefficients=opt.x.tolist(),
               optimizer_success=bool(opt.success), optimizer_message=str(opt.message),
               feasible=bool(feasible), minimum_slack=float(constraints(opt.x)[0].min()), current=report,
               eligible_for_freeze=bool(not control and method in c.MAIN and feasible and report["eligible"]),
               predictions=paths)
    c.write(folder / "result.json", row)
    print("REPRESENTATION_JOINT_FIT", name, report["mean_gain_percent"], report["metric_wins"], row["eligible_for_freeze"], flush=True)
    return row


def main():
    c.guard()
    assert c.read(c.P / "foundation_coordinates_20261022/runs/native_verification.json")["passed"]
    gradient_checks = []
    for method in c.METHODS:
        score = Score(method)
        x = np.r_[np.full(score.k-1,.02345),.0001234]
        v, j = score.calc(x)
        for k in range(score.k):
            step = np.eye(score.k)[k]*1e-7
            error = float(np.max(abs((score.calc(x+step)[0]-score.calc(x-step)[0])/2e-7-j[..., k])))
            assert error < .001
            gradient_checks.append(dict(method=method, coefficient=k, max_abs=error))
        np.testing.assert_allclose(v, c.ev.evaluate(score.predictions(x))["ratios"], rtol=0, atol=1e-11)
    c.write(c.ROOT / "runs/gradient_checks.json", dict(passed=True, checks=gradient_checks))
    rows = [fit(method, excluded) for method in c.METHODS for excluded in c.EXCLUDES]
    controls = [fit("joint", excluded, True) for excluded in c.EXCLUDES]
    c.write(c.ROOT / "runs/development.json", dict(rows=rows, controls=controls, total_fits=12))
    matched_controls = [r for r in rows+controls if r["control"] and r["current"]["eligible"]]
    control_gain = max([c.standalone_gain()] + [r["current"]["mean_gain_percent"] for r in matched_controls])
    for row in rows:
        row["control_gain_percent"] = control_gain
        row["mechanism_above_control"] = bool(row["current"]["mean_gain_percent"] > control_gain+1e-7)
        row["eligible_for_freeze"] = row["eligible_for_freeze"] and row["mechanism_above_control"]
    ranking = sorted([r for r in rows if r["eligible_for_freeze"]],
                     key=lambda r: (r["current"]["metric_wins"] != 5, -round(r["current"]["mean_gain_percent"], 7),
                                    sum(x*x for x in r["coefficients"]), r["name"]))
    selected = []
    for row in ranking:
        if any(row["method"] == x["method"] and np.allclose(row["coefficients"], x["coefficients"], rtol=1e-9, atol=1e-10) for x in selected):
            continue
        selected.append(row)
        if len(selected) == 1:
            break
    c.write(c.ROOT / "runs/attribution.json", dict(control_gain_percent=control_gain, rows=rows))
    c.write(c.ROOT / "runs/frozen.json", dict(selected=selected, created_unix=time.time(), CONF_read=False,
            development_sha256=c.sha(c.ROOT / "runs/development.json"),
            protocol_sha256=c.sha(c.ROOT / "protocol.json"),
            source_registration_sha256=c.sha(c.ROOT / "source_registration.json")))
    print("REPRESENTATION_JOINT_FROZEN", [x["name"] for x in selected], flush=True)


if __name__ == "__main__":
    main()
