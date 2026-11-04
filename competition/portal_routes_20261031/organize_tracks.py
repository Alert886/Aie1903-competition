"""Organize Cell 30 and Grid 273 rounds into separated track directories while preserving original paths."""
from pathlib import Path
import shutil
import json

ROOT = Path(r"Z:\Allen's document\大二\AIE1903\数据竞赛")
TRACK_CELL30 = ROOT / "track_cell30"
TRACK_GRID273 = ROOT / "track_grid273"

for d in (
    TRACK_CELL30 / "submissions",
    TRACK_CELL30 / "rounds",
    TRACK_CELL30 / "scripts",
    TRACK_GRID273 / "submissions",
    TRACK_GRID273 / "rounds",
    TRACK_GRID273 / "scripts",
):
    d.mkdir(parents=True, exist_ok=True)

CELL30_ROUNDS = [
    ("round11_cell30_20261102", "R11", "Cell30 constrained risk gate & shape calibration (official baseline 431,151.76)"),
    ("round12_gate_20261102", "R12", "Cell30 gate refinement"),
    ("round13_cell30_20261102", "R13", "Cell30 risk guard"),
    ("round14_dense_cell30_20261102", "R14", "Cell30 dense gate"),
    ("round25_cell30_20261103", "R25", "Cell30 leaderboard gap & event gate"),
    ("round26_cell30_20261103", "R26", "Cell30 mid-range [300k, 1M] protected gate"),
    ("round27_cell30_20261103", "R27", "Cell30 5-loss independent neural/empirical specialists"),
    ("round28_cell30_20261103", "R28", "Cell30 bounded mid-range residual"),
    ("round29_cell30_dual_20261103", "R29", "Cell30 MAE/RMSE dual export"),
    ("round30_cell30_dual_20261103", "R30", "Cell30 2-metric Bayes quantile decision (official 430,505.33 / RMSE 865,587.79)"),
    ("round31_cell30_20261103", "R31", "Cell30 state & new routes"),
    ("round32_cell30_20261103", "R32", "Cell30 burst & horizon study"),
    ("round33_cell30_validation_20261103", "R33", "Cell30 multiscale LSTM & validation protocol"),
    ("round34_cell30_experts_20261103", "R34", "Cell30 foundation expert bank"),
    ("round35_cell30_dynamic_20261103", "R35", "Cell30 dynamic routing"),
    ("round36_cell30_robust_20261103", "R36", "Cell30 flow_worst_day robust minimax gate"),
    ("round36b_cell30_compact_20261103", "R36b", "Cell30 compact gate"),
    ("round37_cell30_protection_20261103", "R37", "Cell30 metric protection"),
    ("round38_cell30_tradeoffs_20261103", "R38", "Cell30 Pareto tradeoff surface"),
    ("round38b_cell30_calibration_20261103", "R38b", "Cell30 scale calibration"),
    ("round39_cell30_weekend_audit_20261103", "R39", "Cell30 weekend shift audit"),
    ("round40_cell30_weekend_20261103", "R40", "Cell30 weekend LSTM"),
    ("round41_cell30_sunday_holdout_20261103", "R41", "Cell30 Sunday holdout protocol"),
    ("round42_cell30_midrange_20261104", "R42", "Cell30 midrange distribution"),
    ("round43_cell30_sunday_development_20261104", "R43", "Cell30 Sunday development"),
    ("round44_cell30_R36_weekend_20261104", "R44", "Cell30 R36 weekend adaptation"),
    ("round45_cell30_consensus_fusion_20261104", "R45", "Cell30 protected consensus fusion"),
    ("round46_cell30_sunday_block_holdout_20261104", "R46", "Cell30 Sunday block holdout"),
    ("round47_cell30_nested_residual_20261104", "R47", "Cell30 nested residual"),
    ("round48_cell30_causal_state_20261104", "R48", "Cell30 strict prefix-only causal rebuild (R45_style_causal_rebuild)"),
    ("round49_cell30_constrained_mixture_20261104", "R49", "Cell30 SLSQP constrained mixture"),
    ("round50_cell30_state_trees_20261104", "R50", "Cell30 causal state-interaction LightGBM trees"),
    ("round51_cell30_risk_heads_20261104", "R51", "Cell30 3-risk-head stacking"),
    ("round52_cell30_five_metric_bayes_20261104", "R52", "Cell30 5-metric Bayes quantile decision"),
    ("round53_cell30_tail_protected_bayes_20261104", "R53", "Cell30 tail-protected Bayes"),
    ("round54_cell30_ultra_high_gate_bayes_20261104", "R54", "Cell30 ultra-high hinge gate (>800k) + 5-metric Bayes (>1% gain)"),
    ("round55_cell30_mae_rmse_regime_quantile_20261104", "R55", "Cell30 MAE/RMSE regime quantile"),
    ("round56_cell30_fourier_regime_hybrid_20261104", "R56", "Cell30 causal weekday Fourier hybrid"),
    ("round57_cell30_dual_regime_fourier_integral_20261104", "R57", "Cell30 dual-regime Fourier + quantile integral"),
    ("round58_cell30_consensus_tail_booster_20261104", "R58", "Cell30 7-expert consensus tail booster"),
    ("round59_cell30_pareto_bridge_and_bound_20261104", "R59", "Cell30 Pareto bridge & bound"),
    ("round60_cell30_gpu_representations_20261104", "R60", "Cell30 RTX 5090 multi-representation (asinh/totalshare/downsample3)"),
    ("round61_cell30_cell_scale_calibrated_gpu_pareto_20261104", "R61", "Cell30 per-cell weekday clock scale calibration"),
    ("round62_cell30_sunday_purged_context_20261104", "R62", "Cell30 Sunday-purged context diagnostic"),
    ("round63_cell30_per_cell_shrinkage_routing_20261104", "R63", "Cell30 per-cell softmin shrinkage routing"),
    ("round64_cell30_toto2_t0beta_families_20261104", "R64", "Cell30 Datadog Toto-2-1B/22M & T0-beta GPU inference (5/5 win)"),
    ("round78_cell30_diurnal_four_zone_20261104", "R78", "Cell30 Diurnal-Phase Conditioned 4-Zone Synthesis"),
    ("round81_cell30_eight_phase_harmonic_bayes_20261104", "R81", "Cell30 8-Phase Fine Diurnal Partition, 14-Model 33-Quantile Bayes & Clock-Harmonic Gating (Outer +1.58%, All-5 +2.11%)"),
    ("round83_cell30_sunday16h_upweighted_20261105", "R83", "Cell30 Sunday 16h 4x-Upweighted Training & 8h Dev Isolation (5/5 win over R81, Outer -1.60%, All-5 -2.14%, Latest)"),
    ("round65_cell30_seven_family_grand_pareto_20261104", "R65", "Cell30 7-family grand Pareto bridge"),
    ("round78_cell30_diurnal_four_zone_20261104", "R78", "Cell30 Diurnal-Phase Conditioned 4-Zone Synthesis & Relative-Risk Tree (Latest)"),
]

GRID273_ROUNDS = [
    ("round07_20261102", "R07", "Grid273 state LSTM & risk gate"),
    ("round08_mape_20261102", "R08", "Grid273 3-seed direct MAPE LSTM"),
    ("round09_20261102", "R09", "Grid273 Toto 2.5B risk gate"),
    ("round10_20261102", "R10", "Grid273 loss-aligned log-ratio LSTM + Toto tail decoder"),
    ("round15_grid273_20261102", "R15", "Grid273 conditioned state residuals"),
    ("round16_grid273_20261102", "R16", "Grid273 5-metric minimax state support (official 132,328.97 / 569,812.24)"),
    ("round17_specialists_20261103", "R17", "Grid273 5-loss independent neural/empirical/tail-moment specialists"),
    ("round18_grid273_20261103", "R18", "Grid273 zero-sum centered shape gate"),
    ("round19_active_20261103", "R19", "Grid273 parent-cell bounded projection (official 132,675.82 / 569,185.21)"),
    ("round20_robust_20261103", "R20", "Grid273 official feedback overfit audit & robust selection"),
    ("round21_shared_20261103", "R21", "Grid273 shared low-dim gate"),
    ("round22_protected_20261103", "R22", "Grid273 protected midrange gate"),
    ("round23_middle_20261103", "R23", "Grid273 middle regime study"),
    ("round24_dual_20261103", "R24", "Grid273 MAE/RMSE dual specialist blend"),
    ("round66_grid273_sunday_protocol_20261104", "R66-R70", "Grid273 Sunday holdout + 234 RTX 5090 7-family runs (official 127,380.60 / 556,363.22)"),
    ("round74_grid273_relative_risk_pareto_20261104", "R71-R74", "Grid273 relative-risk LightGBM + harmonic specialist routing"),
    ("round75_grid273_bayes_consensus_pareto_20261104", "R75", "Grid273 10-model 33-point Bayes decision (official 130,094.43 / MAPE 523.99 / M1e4 47.58 / M1e5 40.59)"),
    ("round76_grid273_four_zone_synthesis_20261104", "R76", "Grid273 discrepancy correction & 4-Zone Decoupled Specialist Synthesis (q90 restored to 987k)"),
    ("round77_grid273_diurnal_four_zone_20261104", "R77", "Grid273 Diurnal-Phase Conditioned 4-Zone Synthesis (5/5 win over R76)"),
    ("round79_grid273_harmonic_hazard_5phase_20261104", "R79", "Grid273 Cell-Harmonic Hazard Gating & 5-Phase Diurnal Synthesis (+5.09% 5/5 win over R77)"),
    ("round80_grid273_eight_phase_specialist_synthesis_20261104", "R80", "Grid273 8-Phase Fine Diurnal Partition & Multi-Round Specialist Bank (+1.07% 5/5 win over R79, +5.93% over R77)"),
    ("round82_sunday_8h_dev_16h_upweighted_20261104", "R82", "Grid273 & Cell30 Stratified 8h Sunday Dev Split & 16h Sunday-Upweighted Training (+6.80% on 8h Sunday Dev, 5/5 win over R80, Latest)"),
]


def sync_track(track_dir, rounds_list, csv_prefix, script_patterns):
    # 1. Copy top-level submission CSVs:
    for p in sorted(ROOT.glob(f"{csv_prefix}*.csv")):
        shutil.copy2(p, track_dir / "submissions" / p.name)

    # 2. Copy lightweight summary artifacts (plan.json, evaluation.json, README.md, *metrics*.csv, submissions/) for each round:
    for folder_name, r_tag, desc in rounds_list:
        src = ROOT / folder_name
        if not src.exists():
            continue
        dst = track_dir / "rounds" / f"{r_tag}_{folder_name}"
        dst.mkdir(parents=True, exist_ok=True)
        for fname in ("plan.json", "evaluation.json", "README.md", "release_notes.md", "comparison.json", "selection.json"):
            if (src / fname).exists():
                shutil.copy2(src / fname, dst / fname)
        for mcsv in src.glob("*metrics*.csv"):
            shutil.copy2(mcsv, dst / mcsv.name)
        if (src / "submissions").exists():
            sub_dst = dst / "submissions"
            sub_dst.mkdir(parents=True, exist_ok=True)
            for f in (src / "submissions").iterdir():
                if f.is_file():
                    shutil.copy2(f, sub_dst / f.name)

    # 3. Copy track-specific scripts:
    portal = ROOT / "portal_routes_20261031"
    for pat in script_patterns:
        for s in portal.glob(pat):
            shutil.copy2(s, track_dir / "scripts" / s.name)


sync_track(
    TRACK_CELL30,
    CELL30_ROUNDS,
    "cell30_",
    ["round11*.py", "round13*.py", "round14*.py", "round25*.py", "round26*.py", "round27*.py", "round28*.py", "round29*.py", "round30*.py", "round31*.py", "round32*.py", "round33*.py", "round34*.py", "round35*.py", "round36*.py", "round37*.py", "round38*.py", "round39*.py", "round40*.py", "round41*.py", "round42*.py", "round43*.py", "round44*.py", "round45*.py", "round46*.py", "round47*.py", "round48*.py", "round49*.py", "round50*.py", "round51*.py", "round52*.py", "round53*.py", "round54*.py", "round55*.py", "round56*.py", "round57*.py", "round58*.py", "round59*.py", "round60*.py", "round61*.py", "round62*.py", "round63*.py", "round64*.py", "round65*.py", "round78*.py", "round81*.py", "round83*.py", "test_round78*.py", "test_round81*.py", "test_round83*.py"],
)

sync_track(
    TRACK_GRID273,
    GRID273_ROUNDS,
    "grid273_",
    ["round07*.py", "round08*.py", "round09*.py", "round10*.py", "round15*.py", "round16*.py", "round17*.py", "round18*.py", "round19*.py", "round20*.py", "round21*.py", "round22*.py", "round23*.py", "round24*.py", "round66*.py", "round74*.py", "round75*.py", "round76*.py", "round77*.py", "round79*.py", "round80*.py", "round82*.py", "test_round74*.py", "test_round75*.py", "test_round76*.py", "test_round77*.py", "test_round79*.py", "test_round80*.py", "test_round82*.py"],
)

print("TRACK_CELL30 and TRACK_GRID273 organized successfully.")





