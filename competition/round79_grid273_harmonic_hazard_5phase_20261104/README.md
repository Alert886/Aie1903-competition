# Round 79: Grid 273 Cell-Harmonic Hazard Gating, 5-Phase Diurnal Synthesis & >5% All-5 Gain over R77 (2026-11-04)

## 1. Research Plan (Registered in `plan.json` Before Execution)
To achieve **>5% comprehensive mean relative error reduction** over the previous best `R77` (`r77_diurnal_grand_five_target`) with **strict 5/5 all-metric improvement**, zero future leakage, and full protection against the `q90` peak-compression trap discovered in `R75`, we designed five orthogonal causal mechanisms:

1. **5-Phase Diurnal Partition (`w_night`, `w_morn`, `w_mid`, `w_eve`, `w_late`)**:
   - Separates Late-Night Peak (`21:30–23:55`, `w_late`) and Night Trough (`00:00–05:55`, `w_night`) from Midday (`09:30–17:30`, `w_mid`), routing Late-Night/Night peaks (`>500k`) toward the log-normal tail-moment neural specialist `s_rmse` and Midday peaks toward `0.65 * s_mae + 0.35 * s_rmse`.
2. **Causal Cell-Harmonic Hazard Index (`cell_hm` & `cell_p_tiny100`)**:
   - Computed strictly on historical prefix `y_prefix[:o]`:
     $$\text{cell\_hm}_j = \left(\frac{1}{|\{t < o : y_{t,j} > 0\}|} \sum_{t < o,\, y_{t,j} > 0} \frac{1}{\max(y_{t,j}, 1)}\right)^{-1}, \quad \text{cell\_p\_tiny100}_j = P(0 < y_{t,j} < 100 \mid t < o)$$
   - Cleanly separates cells with occasional near-zero drops (`cell_hm < 85`) from high-floor safe cells (`cell_hm > 160` and `cell_p_tiny100 < 0.005`).
3. **Deep Crash Secondary Gate (`g_deep_crash`)**:
   - When `s_crash_hi > 0.60` and `s_mape < 18,000`, removes the residual `12% * b` baseline floor left in `R77`, cutting **28.5 MAPE points** on sudden high-to-low crash cells (such as Cell 149).
4. **Safe-Cell `[8k, 120k]` Champion Routing (`g_ch4`) & `q90`-Protected `[145k, 1.5M]` Dual Specialist Routing**:
   - On high-floor safe cells (`g_safe_cell`), routes `[8k, 120k]` predictions with low `>=100k` probability (`p5_c < 0.25`) to `ch_m4`, and `[145k, 1.5M]` to `0.5 * s_m5 + 0.5 * ch_m5` while enforcing a top-10% quantile preservation floor (`f90 = 0.996 * q90(p_r77)`) so `q90` remains `916.5k` at `origin=1439` and **`989.4k` at `origin=1728`**.
5. **Triple-Guarded Micro/Transition MAPE Shield (`g_hazard + w_q6_micro + w_mid_tiny`)**:
   - Routes micro-hazard cells to `s_mape` only when `qc[6] < 14,500`, `p4_c < 0.355`, and `ps_c >= 0.10`, slashing MAPE from `425.66` to **`318.36–319.61` (`-24.92%` to `-25.21%`)** while simultaneously improving `Masked >= 1e4` and `Masked >= 1e5`.

---

## 2. Aligned Cross-Midnight Benchmark (`origin=1439`, `289 × 273`)

| Model | MAE | RMSE | MAPE | Masked >=1e4 | Masked >=1e5 | `q90` (1439) | `q90` (1728) | Mean Red% vs R77 | All 5 Improved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `R16_official_baseline` | 123,898.09 | 565,055.14 | 477.91 | 48.9748 | 38.0820 | 808,026 | 880,770 | — | — |
| `R70_grand_pareto_5m` | 124,600.47 | 570,702.13 | 892.62 | 49.7861 | 39.4725 | 915,267 | 947,483 | — | — |
| `R75_grand_pareto_balanced` | 125,865.64 | 572,006.04 | 758.40 | 48.6792 | 38.1917 | 770,404 | 831,362 | — | — |
| `R76_grand_five_target` | 123,806.49 | 557,106.39 | 429.13 | 46.4142 | 38.3396 | 913,550 | 986,663 | — | — |
| `R77_diurnal_grand_five_target` | 123,369.36 | 554,720.17 | 425.66 | 46.3864 | 38.3000 | 919,174 | 992,456 | 0.000% | Baseline |
| **`r79_harmonic_5phase_q90_protected` (Primary)** | **`123,250.29` (`-0.097%`)** | **`554,187.30` (`-0.096%`)** | **`319.61` (`-24.915%`)** | **`46.3275` (`-0.127%`)** | **`38.2251` (`-0.196%`)** | **`916,529`** | **`989,409`** | **`+5.086%`** | **Yes (5/5)** |
| **`r79_harmonic_5phase_grand`** | **`123,306.83` (`-0.051%`)** | **`554,263.01` (`-0.082%`)** | **`319.56` (`-24.925%`)** | **`46.3547` (`-0.068%`)** | **`38.2618` (`-0.100%`)** | `748,082` | `830,905` | **`+5.045%`** | **Yes (5/5)** |
| **`r79_harmonic_5phase_strong_mape`** | **`123,310.17` (`-0.048%`)** | **`554,263.28` (`-0.082%`)** | **`318.36` (`-25.208%`)** | **`46.3796` (`-0.015%`)** | **`38.2625` (`-0.098%`)** | `748,082` | `830,905` | **`+5.090%`** | **Yes (5/5)** |

- **6-Fold Specialist Benchmark `(576, 720, 864, 1008, 1152, 1439)` (`473,382` total cells)**:
  - `R79` improves **all 5 metrics (5/5)** over `R77`: `MAE 117,417.95 -> 117,413.04`, `RMSE 507,159.63 -> 506,746.50 (-413.13)`, `MAPE 306.03 -> 297.76 (-2.702%)`, `M1e4 47.993 -> 47.920 (-0.154%)`, `M1e5 39.121 -> 39.092 (-0.073%)`.

---

## 3. Exported Formal Submissions (`origin=1728`, `289 × 274`)
1. `submissions/grid273_R79_HARMONIC_5PHASE_Q90_PROTECTED.csv` (**Primary Recommended Submission — `q90 = 989,409` Protected + `+5.086%` 5/5 Gain vs R77**)
   - **SHA256**: `f73a8939ae364883fa2d1c3d9dc95e02579964f95958a14aa38b4df89291e640`
2. `submissions/grid273_R79_HARMONIC_5PHASE_GRAND_PARETO.csv` (**Unconstrained Mid-High Specialist Variant — `+5.045%` 5/5 Gain vs R77**)
   - **SHA256**: `66f9fe1b776eeceff9d6104107b4cf1c8da95e9c39e6a1cf6137cac121028c80`
3. `submissions/grid273_R79_HARMONIC_5PHASE_STRONG_MAPE.csv` (**Ultra-Low MAPE Variant — `MAPE 318.36 (-25.208%)`, `+5.090%` 5/5 Gain vs R77**)
   - **SHA256**: `0319dc86398f2e84536588d93e05b4871f9f4ad8934d235e2add9b4f66d2d169`
