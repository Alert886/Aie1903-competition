"""Small differentiable DILATE adaptation; no model/prediction cache imports.

The expected timing cost is computed alongside the soft-DTW log partition.
For predecessor paths with Gibbs probabilities p, E[cost] = own_cost + p @
E[predecessor_cost]. This equals <d softDTW / d D, Omega> without explicitly
materializing a Hessian. All recurrence operations retain their gradients.
"""
import torch


def soft_shape_time(cost, gamma=0.01):
    """Return per-trajectory softDTW and expected normalized temporal cost.

    cost: [trajectory, n, n]; monotone (1,0), (0,1), (1,1) paths from (0,0)
    to (n-1,n-1). The time cost at a cell is ((i-j)/n)**2.
    """
    assert cost.ndim == 3 and cost.shape[1] == cost.shape[2]
    batch, n, _ = cost.shape
    assert n >= 2 and gamma > 0
    zero = cost.new_zeros(batch)
    # A finite boundary sentinel avoids 0*inf and NaNs in higher derivatives.
    boundary = cost.new_full((batch,), 1e20)
    r = {(0, 0): zero}
    q = {(0, 0): zero}
    for i in range(1, n + 1):
        r[i, 0] = boundary
        r[0, i] = boundary
        q[i, 0] = zero
        q[0, i] = zero
    for diagonal in range(2, 2 * n + 1):
        cells = [(i, diagonal - i) for i in range(max(1, diagonal - n), min(n, diagonal - 1) + 1)]
        predecessors = [[(i - 1, j - 1), (i - 1, j), (i, j - 1)] for i, j in cells]
        previous_r = torch.stack([torch.stack([r[p] for p in ps], -1) for ps in predecessors], 1)
        previous_q = torch.stack([torch.stack([q[p] for p in ps], -1) for ps in predecessors], 1)
        logits = -previous_r / gamma
        probs = torch.softmax(logits, -1)
        ii = [i - 1 for i, j in cells]
        jj = [j - 1 for i, j in cells]
        this_r = cost[:, ii, jj] - gamma * torch.logsumexp(logits, -1)
        omega = cost.new_tensor([((i - j) / n) ** 2 for i, j in cells])
        this_q = omega[None] + (probs * previous_q).sum(-1)
        for k, cell in enumerate(cells):
            r[cell] = this_r[:, k]
            q[cell] = this_q[:, k]
    return r[n, n], q[n, n]


def auxiliary(point, batch, gamma=0.01):
    """Use only complete visible blocks, slicing before label aggregation."""
    assert point.ndim == 3 and point.shape[-1] == 289
    assert batch["target"].shape == point.shape
    cells = point.shape[1]
    sd = batch["sd"].reshape(cells, 1)
    pieces = []
    counts = []
    for w in range(point.shape[0]):
        # Visibility is time-only and monotone, independent of any label value.
        mask = batch["weight"][w, 0]
        visible = int((mask > 0).sum().item())
        assert torch.all(mask[:visible] > 0) and torch.all(mask[visible:] == 0)
        blocks = min(24, visible // 12)
        counts.append(blocks)
        if blocks < 2:
            continue
        length = blocks * 12
        p = point[w, :, :length].reshape(cells, blocks, 12).mean(-1) / sd
        y = batch["target"][w, :, :length].reshape(cells, blocks, 12).mean(-1) / sd
        cost = (p[:, :, None] - y[:, None, :]).square()
        shape, temporal = soft_shape_time(cost, gamma)
        pieces.append((0.8 * shape + 0.2 * temporal).mean() / blocks)
    if pieces:
        return torch.stack(pieces).mean(), counts
    # Connected zero yields zero gradients for a batch without 24 visible steps.
    return point.sum() * 0.0, counts


def mixed_gradients(main, aux, beta):
    assert len(main) == len(aux) and 0 <= beta <= 1
    e2 = sum(g.detach().double().square().sum() for g in main)
    a2 = sum(g.detach().double().square().sum() for g in aux)
    en, an = e2.sqrt(), a2.sqrt()
    coef = beta * en / (an + 1e-12) if an > 0 else an * 0
    dot = sum((a.detach().double() * b.detach().double()).sum() for a, b in zip(main, aux))
    cosine = dot / (en * an + 1e-12)
    gradients = [a + coef.to(a.dtype) * b for a, b in zip(main, aux)]
    return gradients, dict(main_norm=float(en), auxiliary_norm=float(an), coefficient=float(coef),
                           cosine=float(cosine), auxiliary_ratio=float(coef * an / (en + 1e-12)))
