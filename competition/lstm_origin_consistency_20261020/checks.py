"""Meaningful CPU correctness checks; no optimization updates or DEV scoring."""
import dataclasses
import tempfile
from pathlib import Path
import numpy as np
import torch
import runner as r
from consistency import revision_loss, mix_gradients


def synthetic():
    u, delta, cutoff = 300, 12, 500
    # A sharp peak is allowed. The same absolute curve has zero revision penalty.
    t = torch.arange(900, dtype=torch.float64)
    curve = 12 + torch.sin(t / 30) + 4 * (t == 390)
    earlier = curve[u:u+289][None, None].repeat(1, 3, 1).clone().requires_grad_()
    later = curve[u+delta:u+delta+289][None, None].repeat(1, 3, 1).clone().requires_grad_()
    sd = torch.ones(3, dtype=torch.float64)
    val, visible = revision_loss(earlier, later, [u], [u+delta], cutoff, sd)
    wrong, _ = revision_loss(earlier, later, [u], [u+delta], cutoff, sd, permuted=True)
    assert float(val.detach()) == 0. and float(wrong.detach()) > 0. and visible == [188]
    poisoned_a, poisoned_b = earlier.detach().clone(), later.detach().clone()
    poisoned_a[:, :, 200:] = 1000.
    poisoned_b[:, :, 188:] = -1000.
    v2, _ = revision_loss(poisoned_a, poisoned_b, [u], [u+delta], cutoff, sd)
    assert float(v2) == 0.
    # Explicit 289th-step alignment: earlier288 pairs with later276.
    a = torch.zeros(1, 3, 289, dtype=torch.float64)
    b = torch.zeros_like(a)
    a[:, :, 288] = 5
    b[:, :, 276] = 5
    b[:, :, 288] = 123
    v3, used = revision_loss(a, b, [u], [u+delta], 720, sd)
    assert float(v3) == 0 and used == [277]
    # Masked outputs have exactly zero derivative.
    a = torch.randn(1, 3, 289, dtype=torch.float64, requires_grad=True)
    b = torch.randn(1, 3, 289, dtype=torch.float64, requires_grad=True)
    v, _ = revision_loss(a, b, [u], [u+delta], cutoff, sd)
    ga, gb = torch.autograd.grad(v, [a, b])
    assert ga[:, :, :12].abs().sum() == 0 and ga[:, :, 200:].abs().sum() == 0
    assert gb[:, :, 188:].abs().sum() == 0
    # No overlap still yields finite zero with a valid zero-gradient graph.
    empty, _ = revision_loss(a, b, [510], [510], 511, sd, require_pair=False)
    assert torch.isfinite(empty) and float(empty.detach()) == 0.
    return dict(aligned_peak_zero=True, permuted_positive=float(wrong.detach()), future_output_mask_invariant=True,
                step289_alignment=True, masked_output_gradient_zero=True, empty_safe=True)


def gradient_checks():
    g = [torch.tensor([1., 0.])]
    a = [torch.tensor([-100., 0.])]
    m, s = mix_gradients(g, a, .3, True)
    torch.testing.assert_close(m[0], g[0], rtol=0, atol=0)
    assert s["lambda_used"] == 0
    m, s = mix_gradients(g, [torch.tensor([100., 100.])], .3, True)
    assert torch.linalg.vector_norm(m[0] - g[0]) <= .3 + 1e-6
    assert s["cosine"] > 0 and s["lambda_used"] > 0
    zero, zs = mix_gradients(g, a, 0., False)
    torch.testing.assert_close(zero[0], g[0], rtol=0, atol=0)
    null, ns = mix_gradients([torch.zeros(2)], a, .3, True)
    assert ns["lambda_used"] == 0 and null[0].abs().sum() == 0
    for beta in [.1, .3]:
        tiny, ts = mix_gradients(g, [torch.tensor([.001, 0.])], beta, False)
        torch.testing.assert_close(torch.linalg.vector_norm(tiny[0] - g[0]), torch.tensor(beta),
                                   rtol=2e-6, atol=1e-7)
        assert ts["lambda_used"] > 1  # No unintended fixed loss-weight clipping.
    return dict(conflicting_auxiliary_dropped=True, auxiliary_norm_cap=True,
                zero_control_exact=True, zero_norm_safe=True, tiny_auxiliary_norm_ratio_verified=True)


def model_checks():
    r.acc.runtime(42)
    data = r.acc.Data()
    poison = r.acc.Data()
    poison.values[720:] = poison.values[720:][::-1] * 19 + 7
    cfg = r.cfg(42)
    bank = r.acc.Bank(data, 720, cfg, "cpu")
    future = r.acc.Bank(poison, 720, cfg, "cpu")
    for name in ["z", "raw", "enc", "mu", "sd", "base", "globalstats", "hw"]:
        torch.testing.assert_close(getattr(bank, name), getattr(future, name), rtol=0, atol=0)
    assert bank.scales == future.scales
    n = len(bank.origins) - 1
    ids0 = torch.tensor([0, n-3])
    ids1 = ids0 + 2
    b0, b1 = bank.batch(ids0), bank.batch(ids1)
    for ids, b in [(ids0, b0), (ids1, b1)]:
        targets = bank.os[ids, None] + torch.arange(289)[None, :]
        assert (targets[b["mask"][:, 0]] < 720).all()
        assert b["mask"].logical_not().any()
    model = r.acc.Model(cfg).cpu().train()
    recipe = r.configs()[2]
    main, aux, counts, rng = r.objective(model, bank, ids0, ids1, recipe, 42, 1)
    params = list(model.parameters())
    g0 = torch.autograd.grad(main, params, retain_graph=True)
    gs = torch.autograd.grad(aux, params)
    assert all(torch.isfinite(x).all() for x in [*g0, *gs])
    # Change only clamped placeholders. Neither normalizers nor gradient may move.
    def mutate(b):
        c = dict(b)
        mask = b["mask"].expand_as(b["y"])
        c["y"] = torch.where(mask, b["y"], torch.full_like(b["y"], 9e6))
        c["target"] = torch.where(mask, b["target"], torch.full_like(b["target"], 17.))
        return c
    c0, c1 = mutate(b0), mutate(b1)
    out0, out1, rng2 = r.paired_forward(model, c0, c1, 42*10000000+720*1000+1)
    changed_loss = .5 * (r.acc.loss(out0, c0, cfg, bank.scales) + r.acc.loss(out1, c1, cfg, bank.scales))
    gc = torch.autograd.grad(changed_loss, params)
    torch.testing.assert_close(main.detach(), changed_loss.detach(), rtol=0, atol=0)
    for x, y in zip(g0, gc):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    assert rng == rng2
    mixed, stats = mix_gradients(g0, gs, recipe["beta"], True)
    assert all(torch.isfinite(x).all() for x in mixed)
    pred = r.acc.infer(model, bank)
    np.testing.assert_array_equal(pred, r.acc.infer(model, future))
    with tempfile.TemporaryDirectory(prefix="lstm-origin-cpu-") as d:
        path = Path(d) / "state.pt"
        torch.save(model.state_dict(), path)
        restored = r.acc.Model(cfg).cpu()
        restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        np.testing.assert_array_equal(pred, r.acc.infer(restored, bank))
    np.testing.assert_array_equal(r.acc.seasonal(data.values, 720)[0], r.acc.seasonal(data.values, 720)[288])
    return dict(prefix_tensors_and_normalizers_exact=True, late_pair_labels_strictly_prefix=True,
                placeholder_loss_exact=True, placeholder_gradient_exact=True,
                dropout_state_reused=True, model_gradients_finite=True, prefix_prediction_exact=True,
                reload_exact=True, seasonal289_past_only=True, optimizer_updates=0, visible_pair_lengths=counts,
                initial_main_loss=float(main.detach()), initial_auxiliary_loss=float(aux.detach()), gradient_stats=stats)


def main():
    result = dict(passed=True, synthetic=synthetic(), gradients=gradient_checks(), model=model_checks(),
                  device="cpu", GPU_used=False, training_updates=0, DEV_scoring=False, CONF_read=False,
                  sources={p: r.sha(r.ROOT / p) for p in ["checks.py", "consistency.py", "runner.py"]})
    r.write(r.ROOT / "runs/cpu_checks.json", result)
    print(result)


if __name__ == "__main__":
    main()
