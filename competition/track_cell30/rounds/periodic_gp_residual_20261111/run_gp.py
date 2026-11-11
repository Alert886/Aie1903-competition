"""Fit one fixed log-periodic GP perCell using prefix-only marginal likelihood."""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.special import log_ndtr, ndtri_exp
import torch

HERE = Path(__file__).resolve().parent
HEADS = ["MAE", "RMSE", "MAPE", "MAPE_ge_300000", "MAPE_ge_1000000"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def heads(mu, variance):
    assert np.isfinite(mu).all() and np.isfinite(variance).all() and (variance > 0).all()
    sd = np.sqrt(variance)
    tilted = mu-variance
    values = [np.exp(mu), np.exp(mu+variance/2), np.exp(tilted)]
    for threshold in (3e5, 1e6):
        a = (np.log(threshold)-tilted)/sd
        # The median above a has half its upper tail; log survival avoids cancellation.
        log_tail = log_ndtr(-a)-np.log(2.)
        values.append(np.exp(tilted-sd*ndtri_exp(log_tail)))
    result = np.stack(values)
    assert np.isfinite(result).all() and (result > 0).all()
    return result


def run(origin):
    started = time.perf_counter()
    output = HERE/"trained"/f"{origin}.npz"
    if output.exists():
        raise FileExistsError(output)
    path = HERE/"inputs"/f"{origin}.npz"
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["input_sha256"] == sha(path)
    assert metadata["plan_sha256"] == sha(HERE/"PLAN.json")
    assert metadata["source_sha256"] == sha(HERE/"prepare.py")
    assert metadata["max_label_weekday"] < origin-290
    with np.load(path, allow_pickle=False) as data:
        raw = data["history"].copy()
        times = data["timestamps"].copy()
        future = data["future_timestamps"].copy()
    assert raw.shape == (origin-290, 30) and len(future) == 289
    assert times[-1]+300*10**9 == future[0]
    assert np.all(np.diff(np.r_[times, future]) == 300*10**9)
    device = "cuda"
    y = torch.tensor(np.log(np.maximum(raw, 1.)).T, dtype=torch.float64, device=device)
    center = y.mean(dim=1, keepdim=True)
    scale = y.std(dim=1, correction=0, keepdim=True).clamp_min(.1)
    z = (y-center)/scale
    count = len(times)
    t = torch.arange(count, dtype=torch.float64, device=device)/288.
    ft = torch.arange(count, count+289, dtype=torch.float64, device=device)/288.
    d = t[:, None]-t[None, :]
    fd = ft[:, None]-t[None, :]
    identity = torch.eye(count, dtype=torch.float64, device=device)[None]
    bounds = torch.tensor([[.05, 2.5], [.01, .75], [.35, 2.5], [.15, 2.]], device=device, dtype=torch.float64)
    initial = torch.tensor([.9, .25, .65, .75], device=device, dtype=torch.float64)
    fraction = (initial-bounds[:, 0])/(bounds[:, 1]-bounds[:, 0])
    init_theta = torch.logit(fraction)[None].repeat(30, 1)
    theta = torch.nn.Parameter(init_theta.clone())
    optimizer = torch.optim.Adam([theta], lr=.035)

    def parameters():
        return bounds[:, 0]+(bounds[:, 1]-bounds[:, 0])*torch.sigmoid(theta)

    def kernel(distance, params):
        a, b, ell = [params[:, i, None, None] for i in range(3)]
        return a.square()*torch.exp(-2*torch.sin(math.pi*distance).square()/ell.square()-.5*(distance/7).square()) + b.square()*torch.exp(-.5*(distance/2).square())

    loss_log = []
    for step in range(80):
        optimizer.zero_grad(set_to_none=True)
        params = parameters()
        matrix = kernel(d, params)+(params[:, 3, None, None].square()+1e-6)*identity
        chol = torch.linalg.cholesky(matrix)
        alpha = torch.cholesky_solve(z[..., None], chol)
        nll = (.5*(z[..., None]*alpha).sum(dim=(1,2))+torch.log(torch.diagonal(chol,dim1=-2,dim2=-1)).sum(dim=1)+.5*count*math.log(2*math.pi))/count
        loss = nll.mean()+.002*(theta-init_theta).square().mean()
        if not torch.isfinite(loss):
            raise ValueError("nonfinite prefix marginal likelihood")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([theta], 2., error_if_nonfinite=True)
        optimizer.step()
        loss_log.append(float(loss.detach().cpu()))
        if (step+1) % 20 == 0:
            print(origin, "STEP", step+1, "LOSS", loss_log[-1], flush=True)
    with torch.no_grad():
        params = parameters()
        matrix = kernel(d, params)+(params[:, 3, None, None].square()+1e-6)*identity
        chol = torch.linalg.cholesky(matrix)
        cross = kernel(fd, params)
        alpha = torch.cholesky_solve(z[..., None], chol)
        mu = (cross@alpha).squeeze(-1)*scale+center
        solve = torch.linalg.solve_triangular(chol, cross.transpose(-2,-1), upper=False)
        prior = params[:, 0].square()+params[:, 1].square()+params[:, 3].square()
        variance = (prior[:, None]-solve.square().sum(dim=1))*scale.square()
        assert (variance > 0).all()
        mu_np = mu.cpu().numpy().T
        var_np = variance.cpu().numpy().T
        params_np = params.cpu().numpy()
        center_np = center.cpu().numpy().ravel()
        scale_np = scale.cpu().numpy().ravel()
    prediction = heads(mu_np, var_np)
    assert prediction.shape == (5, 289, 30)
    np.savez_compressed(output, cell30=prediction, log_mu=mu_np, log_variance=var_np,
                        parameters=params_np, log_center=center_np, log_scale=scale_np,
                        loss=np.array(loss_log), future_timestamps=future)
    write(output.with_suffix(".json"), {"origin": origin, "heads": HEADS,
        "input_sha256": sha(path), "forecast_sha256": sha(output),
        "script_sha256": sha(Path(__file__)), "plan_sha256": sha(HERE/"PLAN.json"),
        "max_label_weekday": metadata["max_label_weekday"], "independent_teachers": 1,
        "steps": 80, "scored": False, "seconds": time.perf_counter()-started})
    print(origin, "FINISHED", round(time.perf_counter()-started, 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origins", type=int, nargs="+", default=[861, 1150])
    args = parser.parse_args()
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.manual_seed(1903)
    np.random.seed(1903)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    (HERE/"trained").mkdir(exist_ok=True)
    write(HERE/"trained/environment.json", {"python": platform.python_version(), "torch": torch.__version__,
        "numpy": np.__version__, "scipy": scipy.__version__, "gpu": torch.cuda.get_device_name(0),
        "modules": {"torch": torch.__file__, "numpy": np.__file__, "scipy": scipy.__file__},
        "precision": "float64", "script_sha256": sha(Path(__file__))})
    for origin in args.origins:
        run(origin)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
