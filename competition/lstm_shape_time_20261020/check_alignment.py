"""CPU synthetic formula/derivative checks; does not read data or DEV predictions."""
import hashlib
import json
from pathlib import Path
import time
import torch
from alignment import auxiliary, mixed_gradients, soft_shape_time

ROOT = Path(__file__).resolve().parent


def paths(n, i=0, j=0):
    if (i, j) == (n - 1, n - 1):
        return [[(i, j)]]
    result = []
    for di, dj in [(1, 0), (0, 1), (1, 1)]:
        if i + di < n and j + dj < n:
            result += [[(i, j)] + p for p in paths(n, i + di, j + dj)]
    return result


def main():
    torch.set_num_threads(4)
    torch.manual_seed(49017)
    start = time.perf_counter()
    d = torch.rand(2, 3, 3, dtype=torch.float64, requires_grad=True)
    gamma = .17
    r, q = soft_shape_time(d, gamma)
    pp = paths(3)
    path_cost = torch.stack([sum(d[:, i, j] for i, j in p) for p in pp], 1)
    omega = d.new_tensor([sum(((i - j) / 3) ** 2 for i, j in p) for p in pp])
    er = -gamma * torch.logsumexp(-path_cost / gamma, 1)
    eq = (torch.softmax(-path_cost / gamma, 1) * omega[None]).sum(1)
    torch.testing.assert_close(r, er, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(q, eq, rtol=1e-12, atol=1e-12)
    path_gradient = torch.autograd.grad(r.sum(), d, create_graph=True, retain_graph=True)[0]
    clock = torch.arange(3, dtype=d.dtype)
    cell_omega = ((clock[:, None] - clock[None]) / 3).square()
    via_grad = (path_gradient * cell_omega).sum((1, 2))
    torch.testing.assert_close(q, via_grad, rtol=1e-11, atol=1e-12)
    grad_q = torch.autograd.grad(q.sum(), d, retain_graph=True)[0]
    grad_via = torch.autograd.grad(via_grad.sum(), d)[0]
    torch.testing.assert_close(grad_q, grad_via, rtol=1e-10, atol=1e-11)
    assert torch.autograd.gradcheck(lambda x: sum(soft_shape_time(x, gamma)).sum(), (d,),
                                   eps=1e-6, atol=1e-5, rtol=1e-4)

    point = torch.randn(3, 4, 289, dtype=torch.float64, requires_grad=True)
    target = torch.randn_like(point)
    weights = torch.zeros(3, 1, 289, dtype=point.dtype)
    for i, visible in enumerate([289, 37, 23]):
        weights[i, :, :visible] = 1
    batch = dict(target=target, weight=weights, sd=torch.tensor([.2, .5, 1., 2.], dtype=point.dtype))
    value, count = auxiliary(point, batch)
    assert count == [24, 3, 1]
    gradient = torch.autograd.grad(value, point)[0]
    changed = target.clone()
    changed[0, :, 288:] = 1e10
    changed[1, :, 36:] = 1e10
    changed[2] = 1e10
    v2, _ = auxiliary(point, {**batch, "target": changed})
    g2 = torch.autograd.grad(v2, point)[0]
    assert torch.equal(value, v2) and torch.equal(gradient, g2)
    assert torch.count_nonzero(gradient[0, :, 288:]) == 0
    assert torch.count_nonzero(gradient[1, :, 36:]) == 0
    assert torch.count_nonzero(gradient[2]) == 0
    assert torch.isfinite(gradient).all()
    mixed, stats = mixed_gradients([torch.tensor([3., 4.])], [torch.tensor([2., -5.])], .1)
    assert abs(stats["auxiliary_ratio"] - .1) < 1e-10
    zero, zstats = mixed_gradients([torch.tensor([3., 4.])], [torch.zeros(2)], .1)
    assert torch.equal(zero[0], torch.tensor([3., 4.])) and zstats["coefficient"] == 0
    none, nstats = mixed_gradients([torch.tensor([3., 4.])], [torch.tensor([2., -5.])], 0.)
    assert torch.equal(none[0], torch.tensor([3., 4.]))
    report = dict(passed=True, device="cpu", no_data_or_forecast_cache=True,
                  exhaustive_path_count=len(pp), expected_cost_max_abs=float((q-eq).abs().max().detach()),
                  temporal_gradient_max_abs=float((grad_q-grad_via).abs().max()),
                  finite_difference_gradient=True, placeholder_value_and_gradient_exact=True,
                  incomplete_block_gradient_zero=True, step289_auxiliary_gradient_zero=True,
                  normalized_auxiliary_ratio=stats["auxiliary_ratio"], zero_norm_safe=True,
                  seconds=time.perf_counter()-start,
                  sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/"alignment.py", Path(__file__)]})
    out = ROOT/"runs/alignment_cpu_checks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
