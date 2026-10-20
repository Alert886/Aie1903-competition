"""CPU-only diagnostic of old fixed weights, using no labels at/after each outer origin."""
from pathlib import Path
import hashlib
import dataclasses
import json
import sys
import time
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "lstm_accuracy_next"))
import accuracy as acc


def h(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    started = time.perf_counter()
    acc.runtime(42)
    rows = []
    for origin in [720, 864, 1008]:
        for step in [100, 600]:
            path = ROOT / f"lstm_lowrank_20261018/runs/models/none/42/{origin}/step{step:04}.pt"
            ck = torch.load(path, map_location="cpu", weights_only=True)
            accepted = {f.name for f in dataclasses.fields(acc.Config)}
            cfg = acc.Config(**{k: v for k, v in ck["identity"]["config"].items() if k in accepted})
            data = acc.Data()
            # Bank copies raw[:origin]; no post-origin values used by inference.
            bank = acc.Bank(data, origin, cfg, "cpu")
            model = acc.Model(cfg).cpu()
            model.load_state_dict(ck["state_dict"])
            model.eval()
            # Pair spacing = 12 rows = one hour. Last pair has >=6 visible targets.
            eligible = list(range(len(bank.origins) - 3))
            indices = sorted(set(np.linspace(0, len(eligible) - 1, 8).astype(int).tolist()))
            sums = dict(aligned=0.0, unaligned=0.0, scale=0.0, count=0)
            locations = []
            with torch.inference_mode():
                for i in indices:
                    b = bank.batch(torch.tensor([i, i + 2]))
                    p = model(b)["point"].double().numpy()
                    u = bank.origins[i]
                    valid = u + 12 + np.arange(277) < origin
                    # Both quantities refer to target times u+12,...,u+288.
                    delta = (p[0, :, 12:] - p[1, :, :277]) / bank.sd.double().numpy()[:, None]
                    wrong = (p[0, :, :277] - p[1, :, :277]) / bank.sd.double().numpy()[:, None]
                    raw_a, raw_b = np.expm1(p[0, :, 12:]), np.expm1(p[1, :, :277])
                    rel = (raw_a - raw_b) / np.maximum(.5 * (raw_a + raw_b), 1)
                    sums["aligned"] += float(np.square(delta[:, valid]).sum())
                    sums["unaligned"] += float(np.square(wrong[:, valid]).sum())
                    sums["scale"] += float(np.square(rel[:, valid]).sum())
                    sums["count"] += int(delta[:, valid].size)
                    locations.append({"earlier": u, "later": u + 12,
                                      "max_target_used": min(u + 288, origin - 1),
                                      "visible_overlap_points_per_cell": int(valid.sum())})
            rows.append({"outer_origin": origin, "seed": 42, "checkpoint_step": step,
                         "checkpoint": path.relative_to(ROOT).as_posix(), "checkpoint_sha256": h(path),
                         "normalized_log_revision_rms": float(np.sqrt(sums["aligned"] / sums["count"])),
                         "wrong_alignment_log_revision_rms": float(np.sqrt(sums["unaligned"] / sums["count"])),
                         "symmetric_relative_revision_rms": float(np.sqrt(sums["scale"] / sums["count"])),
                         "compared_points": sums["count"], "pairs": locations})
    report = {"purpose": "Mechanism diagnostic only, not candidate scoring/selection",
              "old_weights_only": True, "device": "cpu", "training": False,
              "source_branch": "lstm_lowrank_20261018 none matched control, unchanged normal architecture",
              "why_not_noembed_R0": "Those 20261019 checkpoint files are absent locally; no remote transfer/training started.",
              "outer_DEV_labels_read": False, "CONF_read": False,
              "source_sha256": h(__file__), "rows": rows,
              "limitations": "In-training-prefix instability need not be harmful; accuracy must separately pass preregistered DEV gate.",
              "seconds": time.perf_counter() - started}
    out = HERE / "research/prefix_revision_diagnostic.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    for row in rows:
        print(row["outer_origin"], row["checkpoint_step"],
              round(row["normalized_log_revision_rms"], 6),
              round(row["symmetric_relative_revision_rms"], 6), flush=True)


if __name__ == "__main__":
    main()
