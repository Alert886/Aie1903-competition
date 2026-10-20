"""Absolute-time alignment and bounded auxiliary gradients; no data/model I/O."""
import torch


def revision_loss(earlier, later, early_origins, later_origins, cutoff, sd,
                  delta=12, permuted=False, require_pair=True):
    """Inputs [pairs,cells,289], log1p forecasts. Only prefix-visible common targets."""
    assert earlier.shape == later.shape and earlier.ndim == 3 and earlier.shape[-1] == 289
    assert sd.shape == earlier.shape[1:2] and bool((sd > 0).all())
    terms = []
    used = []
    for i, (u, v) in enumerate(zip(early_origins, later_origins)):
        u, v = int(u), int(v)
        if require_pair:
            assert v == u + delta
        assert u < cutoff and v < cutoff
        # IID control computes an unused auxiliary gradient with the same shape,
        # but its mask still excludes targets at/after the outer origin.
        m = max(0, min(289 - delta, cutoff - (u + delta), cutoff - v))
        if m == 0:
            terms.append((earlier[i].sum() + later[i].sum()) * 0.)
            used.append(0)
            continue
        a = earlier[i, :, delta:delta + m]
        b = later[i, :, :m]
        if permuted and m > 1:
            b = torch.roll(b, shifts=m // 2, dims=-1)
        terms.append(((a - b) / sd[:, None]).square().mean())
        used.append(m)
    return torch.stack(terms).mean(), used


def mix_gradients(main, auxiliary, beta, protected, epsilon=1e-12):
    """No higher-order derivatives. Norm cap applies before global clipping."""
    main = [x.detach() for x in main]
    auxiliary = [x.detach() for x in auxiliary]
    n_main = torch.sqrt(sum(x.float().square().sum() for x in main))
    n_aux = torch.sqrt(sum(x.float().square().sum() for x in auxiliary))
    dot = sum((x.float() * y.float()).sum() for x, y in zip(main, auxiliary))
    cosine = (dot / (n_main * n_aux + epsilon)).clamp(-1, 1)
    cap = (beta * n_main / (n_aux + epsilon)).clamp(max=1)
    if float(n_main) == 0. or float(n_aux) == 0.:
        cap = cap * 0.
    weight = cap * cosine.clamp_min(0) if protected else cap
    mixed = [x + weight.to(x.dtype) * y for x, y in zip(main, auxiliary)]
    stats = dict(main_norm=float(n_main), auxiliary_norm=float(n_aux), cosine=float(cosine),
                 lambda_cap=float(cap), lambda_used=float(weight))
    return mixed, stats
