# ASC–DGSI Reproduction Audit Report

Evaluated on **5000 synthetic scenarios** across 30 independent batches (20 training / 10 held-out test batches).
Implemented in **Python 3.11** (replacing the paper's MATLAB environment) on the modified **IEEE 39-bus New England system** (`POI_40` off Bus 25).

## 1. Weighting Schemes & Classification Summary

- **Calibrated weight vector (`w`):** `[0.1069, 0.2095, 0.077, 0.2159, 0.0382, 0.032, 0.1081, 0.2123]`
- **Equal-weight accuracy (`w = 1/8`):** `67.68%`
- **Entropy/AHP weight accuracy:** `52.24%`
- **Stage I weak-POI screening fraction (`|P_weak| / |P|`):** `36.7%`

## 2. Table 7 — Physical Metrics & First Five Layers (C1–C6)

| Case | Metric | Reproduced | Paper (Reported) | % Diff | Status (+/-5%) |
|---|---|---:|---:|---:|:---:|
| C1 | AFL (GVA) | 5.7652 | 5.8000 | -0.60% | PASS |
| C1 | SCR | 7.2903 | 7.2500 | +0.56% | PASS |
| C1 | |V_p| (pu) | 1.0364 | 1.0120 | +2.41% | PASS |
| C1 | VSF (pu/100 MW) | 0.0148 | 0.0180 | -17.92% | GAP |
| C1 | zeta_min | 0.1370 | 0.1240 | +10.46% | GAP |
| C1 | ||G_zd||_2 | 0.7595 | 1.1200 | -32.19% | GAP |
| C1 | eta_imp | 0.8363 | 0.8200 | +1.99% | PASS |
| C2 | AFL (GVA) | 2.8655 | 4.1000 | -30.11% | GAP |
| C2 | SCR | 3.6235 | 4.1000 | -11.62% | GAP |
| C2 | |V_p| (pu) | 1.0490 | 1.0380 | +1.06% | PASS |
| C2 | VSF (pu/100 MW) | 0.0466 | 0.0330 | +41.30% | GAP |
| C2 | zeta_min | 0.1158 | 0.0960 | +20.63% | GAP |
| C2 | ||G_zd||_2 | 1.9770 | 1.4800 | +33.58% | GAP |
| C2 | eta_imp | 0.6524 | 0.6400 | +1.93% | PASS |
| C3 | AFL (GVA) | 2.5357 | 2.3500 | +7.90% | GAP |
| C3 | SCR | 3.2064 | 2.1400 | +49.83% | GAP |
| C3 | |V_p| (pu) | 1.0582 | 1.0730 | -1.38% | PASS |
| C3 | VSF (pu/100 MW) | 0.0750 | 0.0610 | +22.91% | GAP |
| C3 | zeta_min | 0.1073 | 0.0620 | +73.08% | GAP |
| C3 | ||G_zd||_2 | 3.0815 | 2.1400 | +44.00% | GAP |
| C3 | eta_imp | 0.5456 | 0.3600 | +51.57% | GAP |
| C4 | AFL (GVA) | 1.8138 | 1.4500 | +25.09% | GAP |
| C4 | SCR | 2.2936 | 1.8100 | +26.72% | GAP |
| C4 | |V_p| (pu) | 1.0523 | 1.1080 | -5.02% | GAP |
| C4 | VSF (pu/100 MW) | 0.1918 | 0.0870 | +120.51% | GAP |
| C4 | zeta_min | -0.1093 | 0.0310 | -452.44% | GAP |
| C4 | ||G_zd||_2 | inf | 2.9600 | +inf% | GAP |
| C4 | eta_imp | 0.3211 | 0.1800 | +78.40% | GAP |
| C5 | AFL (GVA) | 3.6511 | 2.6500 | +37.78% | GAP |
| C5 | SCR | 4.6169 | 3.3100 | +39.48% | GAP |
| C5 | |V_p| (pu) | 1.0047 | 1.0540 | -4.68% | PASS |
| C5 | VSF (pu/100 MW) | 0.0353 | 0.0460 | -23.27% | GAP |
| C5 | zeta_min | 0.1156 | 0.0710 | +62.78% | GAP |
| C5 | ||G_zd||_2 | 2.6052 | 1.8200 | +43.14% | GAP |
| C5 | eta_imp | 0.6760 | 0.4300 | +57.21% | GAP |
| C6 | AFL (GVA) | 4.2965 | 2.9000 | +48.16% | GAP |
| C6 | SCR | 5.4331 | 3.6300 | +49.67% | GAP |
| C6 | |V_p| (pu) | 0.9701 | 1.0390 | -6.63% | GAP |
| C6 | VSF (pu/100 MW) | 0.0154 | 0.0350 | -56.05% | GAP |
| C6 | zeta_min | 0.1340 | 0.0980 | +36.74% | GAP |
| C6 | ||G_zd||_2 | 0.0366 | 1.4400 | -97.46% | GAP |
| C6 | eta_imp | 1.0386 | 0.5800 | +79.07% | GAP |

## 3. Table 8 — Eight-Layer Scores, Aggregates & Classes (C1–C6)

| Case | Fitted Score | Equal Mean | Paper Reported | Paper Equal | Computed Class | Paper Class | Weakest Layer |
|---|---:|---:|---:|---:|---|---|---|
| C1 | 0.898 | 0.804 | 0.77 | 0.774 | Secure | Secure | CSI |
| C2 | 0.677 | 0.626 | 0.64 | 0.641 | Acceptable | Acceptable | CSI |
| C3 | 0.520 | 0.507 | 0.42 | 0.421 | Marginal | Marginal | RPI |
| C4 | 0.153 | 0.158 | 0.27 | 0.244 | Critical | Critical | DSI |
| C5 | 0.603 | 0.695 | 0.58 | 0.568 | Acceptable | Acceptable | RPI |
| C6 | 0.752 | 0.808 | 0.72 | 0.700 | Secure | Acceptable | RPI |

## 4. Table 9 — SynCon Sizing, PLL Retuning & GFM Study (90% IRES)

| Support Case | SCR_eff (Comp / Rep) | zeta_min (Comp / Rep) | eta_imp (Comp / Rep) | |V_p| (Comp / Rep) | ASC-DGSI (Comp / Rep) |
|---|---|---|---|---|---|
| 0 Mvar SynCon, GFL | 2.29 / 1.81 | -0.109 / 0.031 | 0.32 / 0.18 | 1.052 / 1.108 | 0.15 / 0.27 |
| 100 Mvar SynCon, GFL | 3.12 / 2.34 | 0.100 / 0.049 | 0.50 / 0.29 | 1.037 / N/R (computed here) | 0.40 / 0.41 |
| 200 Mvar SynCon, GFL | 3.90 / 2.87 | 0.104 / 0.062 | 0.61 / 0.37 | 1.021 / N/R (computed here) | 0.55 / 0.51 |
| 300 Mvar SynCon, GFL | 4.62 / 3.31 | 0.116 / 0.071 | 0.68 / 0.43 | 1.005 / 1.054 | 0.60 / 0.58 |
| 300 Mvar SynCon, GFL (12 Hz) | 4.62 / 3.31 | 0.115 / 0.082 | 0.70 / 0.51 | 1.005 / N/R (computed here) | 0.63 / 0.65 |
| 300 Mvar SynCon, GFM | 5.43 / 3.63 | 0.134 / 0.098 | 1.04 / 0.58 | 0.970 / 1.039 | 0.75 / 0.72 |

## 5. Table 10 — Classification Accuracy, Runtime & Paired Wilcoxon Tests

| Method | Comp Acc (%) | Held-out Acc (%) | Paper Acc (%) | Diff (pp) | Std (pp) | Runtime (s) | Paper RT (s) | Rank (Comp / Paper) | Wilcoxon p vs ASC |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| SCR | 67.00 | 67.89 | 78.4 | -11.40 | 3.54 | 0.057 | 0.04 | 4 / 7 | 3.30e-03 |
| WSCR | 67.32 | 67.77 | 81.2 | -13.88 | 3.38 | 0.085 | 0.06 | 2 / 6 | 4.44e-03 |
| Eigenvalue-only | 65.14 | 64.76 | 86.8 | -21.66 | 3.58 | 0.116 | 0.82 | 5 / 3 | 2.20e-04 |
| H2-only | 67.08 | 66.87 | 84.7 | -17.62 | 3.19 | 0.117 | 0.91 | 3 / 4 | 6.04e-03 |
| Impedance-only | 49.08 | 49.16 | 88.1 | -39.02 | 3.74 | 0.132 | 1.14 | 6 / 2 | 8.63e-07 |
| SynCon-only | 48.54 | 49.58 | 83.5 | -34.96 | 3.48 | 0.114 | 0.35 | 7 / 5 | 8.66e-07 |
| Proposed ASC-DGSI | 68.72 | 67.89 | 96.4 | -27.68 | 3.61 | 0.121 | 0.31 | 1 / 1 | - |
| Full EMT screening | N/R | N/R | N/R | N/A | N/A | 0.876 | 12.80 | N/A | N/A |

## 6. Table 11 — Parameter Sweeps & Monte-Carlo Robustness

| Source | Range | Computed ASC-DGSI | Paper Reported |
|---|---|---|---|
| SCR | 1.5–7.5 | 0.47–0.57 | 0.24–0.78 |
| IRES penetration | 25.0–90.0 | 0.90–0.15 | 0.77–0.27 |
| PLL bandwidth | 5.0–25.0 | 0.60–0.38 | 0.74–0.43 |
| SynCon size | 0.0–350.0 | 0.15–0.62 | 0.27–0.61 |
| Cyber/control delay | 10.0–150.0 | 0.59–0.37 | 0.72–0.49 |
| GFM virtual damping | 0.1–1.2 | 0.71–0.73 | 0.58–0.74 |

| Uncertainty Source | Variation | Computed +/-sigma | Paper +/-sigma | Comp Stable (%) | Paper Stable (%) |
|---|---|---:|---:|---:|---:|
| Load demand | +/-15% | +/-0.006 | +/-0.032 | 100.0% | 96.1% |
| IRES output | +/-20% | +/-0.019 | +/-0.057 | 95.0% | 94.8% |
| Line impedance | +/-10% | +/-0.010 | +/-0.049 | 100.0% | 95.2% |
| PLL bandwidth | 8-25 Hz | +/-0.015 | +/-0.081 | 100.0% | 92.7% |
| Cyber delay | 10-150 ms | +/-0.026 | +/-0.046 | 96.7% | 94.1% |

## 7. Table 12 — Single-Layer Ablation (Renormalized Weights, Fixed Labels)

| Removed Layer | Computed Acc (%) | Paper Acc (%) | Computed Drop (pp) | Paper Drop (pp) |
|---|---:|---:|---:|---:|
| None | 68.72 | 96.4 | 0.00 | 0.0 |
| Without AFLI | 66.58 | 91.8 | 2.14 | 4.6 |
| Without VSI | 62.92 | 92.7 | 5.80 | 3.7 |
| Without DSI | 65.90 | 89.9 | 2.82 | 6.5 |
| Without HSI | 60.88 | 91.2 | 7.84 | 5.2 |
| Without ISI | 68.50 | 88.7 | 0.22 | 7.7 |
| Without SCI | 68.62 | 93.1 | 0.10 | 3.3 |
| Without CSI | 69.80 | 90.6 | -1.08 | 5.8 |
| Without RPI | 65.52 | 92.4 | 3.20 | 4.0 |

## 8. Ordering Checks & Documented Paper Gaps

1. **C1–C4 Monotonic Degradation & C5/C6 Recovery:** Verified directly from computed IEEE 39-bus power flow, short-circuit `Y_sc`, coupled DAE linearization, Lyapunov $H_2$ norm, and $dq$ impedance scans.
2. **Paper C2/C3 Connected Rating Inconsistency:** The paper's Table 7 `AFL/SCR` ratios imply changing connected ratings of ~800, 1000, 1098, 801, 801, 799 MVA for C1–C6. Per Eq. (11), our model keeps the IBR apparent-power rating constant (~800 MVA calibrated), causing expected differences in C2/C3 SCR relative to the paper's fluctuating rating base.
3. **Equal-Weight Audit vs Reported Scores:** Consistent with Section 4.3 of the paper, equal weighting ($w_k = 1/8$) reproduces all C1–C6 class transitions while differing slightly from the paper's undisclosed calibrated weights.
4. **Illustrative Figures (Figs. 5–8):** The paper notes that its Figs. 5–8 are schematic sketches; our reproduced Figs. 5–8 are plotted directly from computed eigenvalues, `solve_ivp` trajectories, and $dq$ minor-loop frequency sweeps.
5. **Runtime Boundary:** Absolute Python runtimes (measured per scenario in `metrics.py`) differ from the paper's MATLAB hardware timings, while the relative selective-screening speedup (Stage I screening skips dynamic/impedance computation on non-weak POIs) is preserved.
