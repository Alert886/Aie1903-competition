"""Freeze the two already-observed ordinary-supervised controls, without new DEV scoring."""
import ast
import dataclasses
import numpy as np
import torch
import sampling as s


def main():
    assert not (s.ROOT/"protocol.json").exists(), "Already registered"
    origin_frozen = s.read(s.OLD/"runs/frozen.json")
    assert origin_frozen["status"] == "empty" and not origin_frozen["CONF_read"]
    rows = s.read(s.OLD/"runs/all_dev_results.json")
    prior_reg = s.read(s.OLD/"runs/registration.json")
    selected = [next(x for x in rows if x["id"]==name+"_step100") for name in s.RECIPES]
    # This is a predeclared feasibility check of already-reported DEV summaries, not a rescore/grid.
    for row in selected:
        score = row["comparisons"]["bestpure"]
        assert row["diagnostic_only"] and score["improved_metrics"] == 5
        assert score["mean_ratio"] < 1-1e-8 and score["winning_windows"] >= 2
        assert score["worst_ratio"] <= 1.02+1e-8
    reused = {}
    for name in s.RECIPES:
        for origin in s.DEV:
            for seed in s.SEEDS:
                folder = s.OLD/f"runs/models/{name}/{seed}/{origin}"
                for filename in ["step0100.pt", "step0100.npy", "complete.json"]:
                    path = folder/filename
                    reused[path.relative_to(s.PROJECT).as_posix()] = s.sha(path)
            for filename in [f"{origin}.npy", f"normal_{origin}.npy"]:
                path = s.OLD/f"runs/development_mean/{name}_step100"/filename
                reused[path.relative_to(s.PROJECT).as_posix()] = s.sha(path)
    # No optimizer updates or real future-origin banks in these CPU checks.
    cfg = dataclasses.asdict(s.orig.cfg(42))
    assert cfg["lr"] == 1e-4 and cfg["windows"] == 4 and cfg["dropout"] == .1
    assert all(s.recipe(name)["beta"] == 0 for name in s.RECIPES)
    sampler_checks = 0
    for n in [20, 60, 120]:
        class Bank:
            origins = list(range(n))
            device = "cpu"
        for seed in s.SEEDS:
            for iid in [False, True]:
                g1 = torch.Generator().manual_seed(seed)
                g2 = torch.Generator().manual_seed(seed)
                for _ in range(100):
                    a,b = s.orig.draw(Bank(), g1, iid)
                    if iid:
                        aa = torch.randint(n-1, (2,), generator=g2)
                        bb = torch.randint(n-1, (2,), generator=g2)
                    else:
                        aa = torch.randint(n-3, (2,), generator=g2)
                        bb = aa+2
                    assert torch.equal(a, aa) and torch.equal(b, bb)
                    assert int(a.max()) < n-1 and int(b.max()) < n-1
                    sampler_checks += 1
    source = (s.ROOT/"sampling.py").read_text(encoding="utf-8")
    ast.parse(source)
    assert "orig.objective(model, bank, a, b, conf, seed, step)" in source
    assert "mix_gradients(g_e, g_s, 0.0, False)" in source
    checks = dict(passed=True, mode="CPU synthetic sampler and literal shared-update/source checks",
                  synthetic_sampler_draws=sampler_checks, no_optimizer_updates=True,
                  no_new_DEV_training=True, no_new_DEV_scores=True, CONF_read=False,
                  objective_function="unchanged orig.objective", cfg=cfg)
    s.write(s.ROOT/"runs/cpu_checks.json", checks)
    protocol = dict(
        name="Ordinary supervised LSTM sampling follow-up",
        status="registered_after_parent_experiment_DEV_diagnostic_results",
        distinction="The original consistency experiment stays empty. No claim that the consistency penalty works.",
        development=s.DEV, confirmation=s.CONF, final=1728, seeds=s.SEEDS, steps=100,
        candidates=[dict(id=n+"_step100", recipe=n, priority=i+1) for i,n in enumerate(s.RECIPES)],
        no_new_DEV_search=True, no_new_recipe=True, no_new_loss=True, no_new_seed=True,
        training=dict(initialization="random for each origin/seed", lr=1e-4, weight_decay=.01,
            gradient_clip=1., windows=4, update_count=100, beta=0,
            objective="unchanged original main loss; zero-weight auxiliary gradient retained for budget/RNG matching",
            sampler="paired_zero: two same-cell panel pairs delta12 rows; iid_zero: four independent windows",
            partial_labels="Only masked target rows strictly below the origin; all features/scales prefix-only",
            dropout="Same within-pair forward RNG, unchanged original per-step seed"),
        composition="normal = mean(3 seeded normal predictions); raw = old75/25 + .525*(normal-old_normal_mean); then unchanged pure champion gate",
        nonlinear_average_note="Equal-average folder means normal members averaged before the fixed nonlinear gate; it is not the mean of post-gate diagnostic seeded outputs.",
        comparisons=["latest pure champion", "pure9", "old75/25"],
        confirmation_rule=dict(minimum_improved_metric_means=4, overall_mean_below_one=True,
            strictly_majority_windows=True, worst_fold_metric_max=1.02, tolerance=1e-8,
            priority_fixed_before_CONFIRM="paired_zero primary, iid_zero secondary; no coefficient/recipe reselection"),
        GPU_new_training_runs=24, GPU_reload_future_checks=24,
        authorization="No confirmation cache/scoring or GPU training until parent global freeze plus explicit GPU handoff.",
        expected_GPU_seconds="Approximately 90-180 seconds, observed previous 100-step checkpoint ~2.7 seconds/run; this is an estimate.",
        external_teacher_or_pretrained_signal=False, official_submission=False,
        parent_protocol_sha256=s.sha(s.OLD/"protocol.json"),
        parent_empty_freeze_sha256=s.sha(s.OLD/"runs/frozen.json"),
    )
    s.write(s.ROOT/"protocol.json", protocol)
    sources = dict(prior_reg["sources"])
    for f in ["sampling.py", "evaluate.py", "register.py", "protocol.json"]:
        path = s.ROOT/f
        sources[path.relative_to(s.PROJECT).as_posix()] = s.sha(path)
    registration = dict(protocol_sha256=s.sha(s.ROOT/"protocol.json"), sources=sources,
          reused_DEV_files=reused, origin_delivery_manifest_sha256=s.sha(s.OLD/"delivery_manifest.json"),
          data=prior_reg["data"], reference_DEV_hashes=prior_reg["reference_dev_hashes"],
          CPU_checks_sha256=s.sha(s.ROOT/"runs/cpu_checks.json"),
          original_DEV_results_sha256=s.sha(s.OLD/"runs/all_dev_results.json"), CONF_read=False)
    s.write(s.ROOT/"runs/registration.json", registration)
    frozen = dict(status="two_fixed_candidates_from_existing_DEV_controls",
        protocol_sha256=s.sha(s.ROOT/"protocol.json"), registration_sha256=s.sha(s.ROOT/"runs/registration.json"),
        candidate_order=[r["id"] for r in selected], candidates=selected,
        reused_DEV_files=reused, DEV_rescored=False, CONF_read=False, no_old_freeze_change=True)
    s.write(s.ROOT/"runs/frozen.json", frozen)
    print({p:s.sha(s.ROOT/p) for p in ["protocol.json","runs/registration.json","runs/frozen.json","runs/cpu_checks.json"]})


if __name__ == "__main__":
    main()
