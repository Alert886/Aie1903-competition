"""ModernTCN-inspired temporal convolution encoder swap inside normal-head LSTM stack.

REASSESSMENT §五: keep Bank / future query / loss; only replace the LSTM encoder.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np

import round_common as rc

ROOT = rc.ROOT
sys.path.insert(0, str(rc.HOME / "lstm_accuracy_next"))
sys.path.insert(0, str(rc.HOME / "lstm_pure_next"))


def register():
    assert not (ROOT / "protocol_modern_tcn.json").exists()
    rc.write(
        ROOT / "protocol_modern_tcn.json",
        {
            "created_unix": time.time(),
            "track": "modern_tcn_encoder_swap",
            "head": "normal",
            "lookback": 288,
            "horizon": 289,
            "dev": rc.DEV,
            "updates": [100, 300],
            "seed": 42,
            "encoders": ["lstm", "modern_tcn"],
            "design": "1 LSTM control + 1 ModernTCN-inspired conv encoder × 3 DEV × 2 checkpoints.",
            "sources": [
                {
                    "url": "https://github.com/luodhhh/ModernTCN",
                    "use": "DWConv + PWConv temporal block design inspiration only.",
                }
            ],
            "status": rc.status_snapshot(),
        },
    )
    print("REGISTERED modern_tcn protocol", flush=True)


def _require_torch():
    try:
        import torch
        from torch import nn
        from torch.nn import functional as F
    except ImportError as exc:
        raise SystemExit(
            "PyTorch required for ModernTCN track. Install e.g.\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
            f"Original error: {exc}"
        )
    return torch, nn, F


def build_swap_model(cfg, torch, nn, F):
    from accuracy import Model as BaseModel  # type: ignore

    class DWConvBlock(nn.Module):
        def __init__(self, d, kernel=7, dropout=0.1):
            super().__init__()
            self.dw = nn.Conv1d(d, d, kernel_size=kernel, padding=kernel // 2, groups=d)
            self.pw1 = nn.Conv1d(d, d * 2, kernel_size=1)
            self.pw2 = nn.Conv1d(d * 2, d, kernel_size=1)
            self.norm = nn.LayerNorm(d)
            self.drop = nn.Dropout(dropout)

        def forward(self, t):
            x = self.dw(t.transpose(1, 2))
            x = self.pw2(F.gelu(self.pw1(x)))
            x = self.drop(x).transpose(1, 2)
            return self.norm(t + x)

    class ModernEncoder(nn.Module):
        def __init__(self, d, dropout):
            super().__init__()
            self.blocks = nn.ModuleList(
                [DWConvBlock(d, kernel=k, dropout=dropout) for k in (7, 15)]
            )

        def forward(self, t):
            h = t
            for block in self.blocks:
                h = block(h)
            return h

    class SwapModel(BaseModel):
        def __init__(self, cfg):
            super().__init__(cfg)
            if getattr(cfg, "encoder", "lstm") == "modern_tcn":
                self.tcn = ModernEncoder(cfg.width, cfg.dropout)

        def forward(self, b):
            if getattr(self.cfg, "encoder", "lstm") != "modern_tcn":
                return super().forward(b)
            cfg = self.cfg
            x = b["x"]
            n, c, l = x.shape
            d = cfg.width
            wm = x.mean(-1, keepdim=True)
            ws = x.std(-1, keepdim=True, unbiased=False).clamp_min(0.1)
            z = (x - wm) / ws
            basez = (b["base"] - b["mu"][None, :, None]) / b["sd"][None, :, None]
            peer = torch.zeros_like(z)
            peerbase = torch.zeros_like(basez)
            hist = z
            pooled = []
            for k in [13, 73]:
                pooled.append(
                    F.avg_pool1d(
                        F.pad(hist.reshape(n * c, 1, l), (k // 2, k // 2), mode="replicate"),
                        k,
                        stride=1,
                    ).reshape(n, c, l)
                )
            shared = torch.cat([b["clock"], b["global"]], -1)[:, None].expand(-1, c, -1, -1)
            features = torch.cat(
                [
                    hist[..., None],
                    shared,
                    pooled[0][..., None],
                    pooled[1][..., None],
                    peer[..., None],
                    (hist - peer)[..., None],
                ],
                -1,
            )
            tokens = self.projection(features.reshape(n * c, l // cfg.patch, cfg.patch * 9))
            sequences = []
            for scale in [1, 3, 6] if cfg.multiscale else [1]:
                t = tokens if scale == 1 else F.avg_pool1d(tokens.transpose(1, 2), scale).transpose(1, 2)
                h = self.encnorm(t + self.tcn(t))
                sequences.append(h + self.ff(h))
            memory = torch.cat(sequences, 1)
            context = self.context(
                torch.cat([self.embedding.weight[None].expand(n, -1, -1), wm, ws], -1)
            ).reshape(n * c, 1, d)
            step = torch.arange(0, 289, 4, device=x.device)
            phase = b["future"][:, None].expand(-1, c, -1, -1)[:, :, step]
            pos = (step.float() / 288)[None, None, :, None].expand(n, c, -1, 1)
            ownbase = ((basez - wm) / ws)[:, :, step, None]
            otherbase = peerbase[:, :, step, None]
            level = wm[:, :, None, :].expand(-1, -1, len(step), -1)
            spread = ws[:, :, None, :].expand(-1, -1, len(step), -1)
            query = (
                self.future(torch.cat([phase, pos, ownbase, otherbase, level, spread], -1)).reshape(
                    n * c, len(step), d
                )
                + context
            )
            decoded = self.attention(query, memory, memory, need_weights=False)[0]
            raw = self.head(self.norm(query + decoded)).transpose(1, 2)
            raw = (
                F.interpolate(raw, size=289, mode="linear", align_corners=True)
                .transpose(1, 2)
                .reshape(n, c, 289, -1)
            )
            factor = ws * b["sd"][None, :, None]
            center = cfg.prior * b["base"] + (1 - cfg.prior) * (
                wm * b["sd"][None, :, None] + b["mu"][None, :, None]
            )
            loc = center + raw[..., 0] * factor
            sigma = (0.1 + F.softplus(raw[..., 1])).clamp_max(2.0) * factor
            sigma = sigma.clamp(0.03, 1.5)
            beta = -0.5 + 0.75 * torch.sigmoid((loc - np.log(3e5)) / 0.8)
            return {"point": loc + beta * sigma.square(), "location": loc, "sigma": sigma}

    return SwapModel(cfg)


def train_one(encoder: str, origin: int, updates: int = 300, seed: int = 42, device: str = "cpu"):
    torch, nn, F = _require_torch()
    from accuracy import Config, loss, runtime, infer  # type: ignore
    from pure_lstm import Bank  # type: ignore

    out = ROOT / f"runs/modern_tcn/{encoder}/seed{seed}/{origin}"
    pred_path = out / f"prediction{updates:04d}.npy"
    if (out / "complete.json").exists() and pred_path.exists():
        return rc.read(out / "complete.json")
    out.mkdir(parents=True, exist_ok=True)
    runtime(seed)
    cfg = Config(name=f"{encoder}_normal", head="normal", seed=seed, multiscale=True, metric_weight=3.0)
    cfg.encoder = encoder  # type: ignore
    data = rc.Data()
    bank = Bank(data, origin, cfg, device, training=True)
    model = build_swap_model(cfg, torch, nn, F).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    start = time.perf_counter()
    history = []
    values = []
    for step in range(1, updates + 1):
        model.train()
        n_train = max(len(bank.origins) - 1, 1)
        ids = torch.randint(n_train, (cfg.windows,), device=device)
        b = bank.batch(ids)
        opt.zero_grad(set_to_none=True)
        v = loss(model(b), b, cfg, bank.scales)
        assert torch.isfinite(v)
        v.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        values.append(float(v.detach()))
        if step in {100, 300, updates}:
            np.save(out / f"prediction{step:04d}.npy", infer(model, bank))
            row = {"step": step, "loss": float(np.mean(values[-50:])), "seconds": time.perf_counter() - start}
            history.append(row)
            print(encoder, origin, row, flush=True)
    meta = {
        "encoder": encoder,
        "origin": origin,
        "updates": updates,
        "seed": seed,
        "params": int(sum(p.numel() for p in model.parameters())),
        "history": history,
        "seconds": time.perf_counter() - start,
        "data": data.fingerprint,
        "predictions": {
            str(s): rc.sha(out / f"prediction{s:04d}.npy")
            for s in sorted({100, 300, updates})
            if (out / f"prediction{s:04d}.npy").exists()
        },
    }
    rc.write(out / "complete.json", meta)
    torch.save({"config": dataclasses.asdict(cfg), "state_dict": model.state_dict(), "encoder": encoder}, out / "model.pt")
    return meta


def run_dev(device="cpu"):
    assert (ROOT / "protocol_modern_tcn.json").exists()
    data = rc.Data()
    rows = []
    for encoder in ["lstm", "modern_tcn"]:
        for origin in rc.DEV:
            train_one(encoder, origin, updates=300, seed=42, device=device)
            for updates in [100, 300]:
                path = ROOT / f"runs/modern_tcn/{encoder}/seed42/{origin}/prediction{updates:04d}.npy"
                pred = np.load(path)
                y = data.values[origin : origin + rc.HORIZON]
                seasonal = rc.seasonal_geometric(data.values[:origin], origin)
                rows.append(
                    {
                        "name": f"{encoder}_u{updates}_o{origin}",
                        "encoder": encoder,
                        "updates": updates,
                        "origin": origin,
                        **rc.report_vs_reference(y, pred, seasonal),
                    }
                )
    rc.write(ROOT / "runs/modern_tcn/screen.json", rows)
    summary = []
    for encoder in ["lstm", "modern_tcn"]:
        folds = [r for r in rows if r["encoder"] == encoder and r["updates"] == 300]
        summary.append({"encoder": encoder, "updates": 300, **rc.aggregate_dev(folds)})
    rc.write(ROOT / "runs/modern_tcn/summary.json", summary)
    print("SUMMARY", [{k: s[k] for k in ("encoder", "mean_gain_percent", "metric_wins")} for s in summary], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["register", "train", "smoke"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--encoder", default="modern_tcn")
    parser.add_argument("--origin", type=int, default=720)
    parser.add_argument("--updates", type=int, default=100)
    args = parser.parse_args()
    if args.command == "register":
        register()
    elif args.command == "smoke":
        train_one(args.encoder, args.origin, args.updates, device=args.device)
    elif args.command == "train":
        run_dev(args.device)
