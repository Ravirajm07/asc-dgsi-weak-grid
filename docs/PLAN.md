# Implementation Plan — ASC–DGSI Reproduction

Full Python reproduction of Katkar & Patil, *"Multidomain Stability Assessment of Inverter-Based Renewable-Dominated Weak Grids Using an AFL–SynCon–Cyber-Physical Dynamic Grid-Strength Index"* (`docs/Grid_Strength.pdf`).

> **Note on platform:** The original paper evaluated the framework in MATLAB. This reproduction is implemented in Python 3.11 (`numpy`, `scipy`, `python-control`, `pandapower`, `scikit-learn`, `optuna`, `numba`, `matplotlib`, `fastapi`) with a React + TypeScript + Vite + Tailwind + Recharts/Plotly web frontend.

---

## 1. Repository Layout

```text
MODEL_3_GRID/
├── config/
│   ├── system.yaml              # IEEE 39-bus POI topology, IBR, SynCon, base defaults
│   ├── normalization.yaml       # Fixed (x_min, x_max) bounds & sub-weights (alpha, beta, gamma, chi, omega)
│   ├── labels.yaml              # Independent time-domain stability label thresholds
│   ├── actions.yaml             # Table 4 & Table 13 weakest-layer -> corrective action rules
│   ├── calibration.yaml         # Search space and objective weights for Optuna calibration
│   ├── calibrated.yaml          # Frozen calibrated parameters & weights (training-split fit)
│   └── paper_targets.yaml       # Paper's reported Tables 7–12 values (targets + comparison column only)
├── data/
│   ├── raw/                     # Cached IEEE 39-bus base network artifacts
│   └── processed/
│       ├── scenarios.parquet    # 5000 scenarios (30 batches) + raw metrics + independent labels
│       └── pmu_stream.parquet   # Synthetic 30–60 Hz PMU stream for monitoring mode
├── docs/
│   ├── Grid_Strength.pdf        # Source paper
│   ├── PLAN.md                  # This file: equation/table/figure -> module mapping
│   └── ASSUMPTIONS.md           # Documented assumptions where paper omits data or has inconsistencies
├── src/
│   ├── config_loader.py         # Sole authorized reader of config/ (including paper_targets.yaml)
│   ├── network/                 # Phase 1: IEEE 39-bus modification, PF, Jacobian, Thevenin/AFL/SCR, screening
│   │   ├── ieee39.py            # Modified IEEE 39-bus builder, SG de-commitment & IBR penetration sweep
│   │   ├── powerflow.py         # AC power flow (pandapower + analytical Ybus/Jacobian verification)
│   │   ├── short_circuit.py     # Y_red Thevenin Z_th, AFL, SCR, WSCR, IEC 60909 cross-check, SynCon S_SC^eff
│   │   ├── voltage_sens.py      # Inverse Jacobian S_VP, S_VQ, VSF_p, VLR_p
│   │   └── screening.py         # Stage I screening score Gamma_p and weak-POI set P_weak
│   ├── dynamics/                # Phase 2: Modular DAE, linearization, eigenvalues, H2 norm, dq impedance
│   │   ├── gfl_converter.py     # GFL DAE: SRF-PLL, dq current/P/Q loops, DC-link, LCL, delay (Pade), I_max
│   │   ├── gfm_converter.py     # GFM/Hybrid DAE: VSG/droop, virtual inertia/damping, voltage loop, virtual Z
│   │   ├── syncon.py            # SynCon subtransient model (X''_d, H_SC, D_SC, AVR, optional PSS)
│   │   ├── grid_dae.py          # Coupled POI DAE (SG dynamic equivalent + IBR + SynCon + weak corridor)
│   │   ├── small_signal.py      # Central-difference linearization -> A, B_u, B_d, C, D; eigenvalues, zeta_min, PF
│   │   ├── h2_norm.py           # Continuous-time Lyapunov H2 norm ||G_zd||_2 + unstable-A guard
│   │   ├── impedance.py         # Analytical/linearized dq impedances Z_g^dq(s), Z_c^dq(s), L_p(s), eta_imp, Nyquist
│   │   └── time_domain.py       # Nonlinear stiff solve_ivp simulation (IBR step, 3-ph fault, load step)
│   ├── index/                   # Phase 4: Layers, normalization, aggregation, security gates, actions, planning
│   │   ├── normalization.py     # N^+(x), N^-(x), sat(x) with fixed bounds
│   │   ├── layers.py            # AFLI, VSI, DSI, HSI, ISI, SCI, CSI, RPI
│   │   ├── aggregator.py        # ASC-DGSI = w^T D_p, equal/fitted/entropy/AHP weights, classification
│   │   ├── security_gates.py    # Independent V, I, eigenvalue (RHP), Nyquist encirclement checks
│   │   ├── actions.py           # Weakest-layer argmin + Table 4 / Table 13 corrective action logic
│   │   └── planning.py          # Eq. (49) SynCon/GFM/curtailment optimization
│   ├── data_gen/                # Phase 3: 5000 scenarios + independent labels + PMU stream
│   │   ├── scenarios.py         # Stratified 5000-scenario (or --fast 500) generator across 30 batches
│   │   ├── labeling.py          # Independent time-domain stability labeling (never touches ASC-DGSI)
│   │   └── pmu_stream.py        # 30–60 Hz synthetic PMU streams with drift, disturbances, noise, packet drop
│   ├── evaluation/              # Phase 5 & 6: Baselines, statistics, C1–C6, sweeps, ablation, figures
│   │   ├── baselines.py         # SCR, WSCR, eigenvalue-only, H2-only, impedance-only, SynCon-only threshold fitters
│   │   ├── metrics.py           # Accuracy, misclass, std, 95% CI, per-class P/R, confusion matrix, Wilcoxon
│   │   ├── case_studies.py      # Cases C1–C6 (Tables 7–8), Table 9 SynCon/PLL/GFM study, Table 11 sweeps/MC
│   │   ├── ablation.py          # Table 12 single-layer ablation with weight renormalization
│   │   ├── tables.py            # Generates computed Tables 7–12 JSON/CSV/Markdown vs paper targets
│   │   └── figures.py           # Reproduces Figures 3–12 from computed outputs
│   ├── calibration/             # Phase 7: Optuna calibration on training split + report generation
│   │   ├── calibrate.py         # Tunes allowed inputs on train split -> config/calibrated.yaml
│   │   └── report.py            # Writes reports/reproduction_report.md with % errors & gap analysis
│   └── api/                     # Phase 8: FastAPI + WebSocket backend
│       ├── main.py              # FastAPI app, CORS, startup model/data cache
│       ├── schemas.py           # Pydantic request/response models
│       ├── routes.py            # /api/assess, /api/screen, /api/plan, /api/results/{table_id}
│       └── ws_monitor.py        # WS /ws/monitor streaming PMU + live ASC-DGSI + alarm trigger
├── frontend/                    # Phase 9: React + Vite + Tailwind + Recharts + Plotly
│   ├── package.json
│   └── src/
│       ├── pages/LiveAssessment.tsx
│       ├── pages/NetworkScreening.tsx
│       ├── pages/LiveMonitoring.tsx
│       ├── pages/Planning.tsx
│       └── pages/ResultsReproduction.tsx
├── reports/
│   ├── figures/                 # Generated PNG/SVG figures 3–12
│   └── reproduction_report.md   # Paper vs reproduced audit report
├── tests/
│   ├── test_no_hardcoded_results.py
│   ├── test_static_layer.py
│   ├── test_dynamics.py
│   ├── test_index.py
│   ├── test_labeling_independence.py
│   ├── test_pipeline_e2e.py
│   └── e2e/test_frontend.py     # Playwright smoke test
├── Makefile
└── pyproject.toml
```

---

## 2. Equation-to-Module Mapping

| Equations | Topic / Symbol | Target Module & Function |
|---|---|---|
| Eqs. (1)–(6) | Complex bus voltages, $\mathbf{Y}_{bus}$, net injections $P_i, Q_i$, AC PF, Jacobian blocks $\mathbf{J}_{P\delta}, \mathbf{J}_{PV}, \mathbf{J}_{Q\delta}, \mathbf{J}_{QV}$ | `src/network/powerflow.py` (`solve_powerflow`, `compute_jacobian_blocks`) |
| Eqs. (7)–(8) | System penetration $\rho_R$ and local POI penetration $\rho_{R,p}$ | `src/network/ieee39.py` (`compute_penetration_ratios`) |
| Eqs. (9), (74) | Renewable penetration index $RPI_p$ | `src/index/layers.py` (`compute_rpi`) |
| Eqs. (10)–(11) | Thevenin $Z_{th,p} = [\mathbf{Y}_{red}^{-1}]_{pp}$, $AFL_p = \|V_p\|^2 / \|Z_{th,p}\|$, $SCR_p = S_{SC,p}/S_{R,p}$ | `src/network/short_circuit.py` (`compute_thevenin_afl_scr`, `cross_check_iec60909`) |
| Eqs. (12), (55) | Network-strength layer $AFLI_p$ | `src/index/layers.py` (`compute_afli`) |
| Eqs. (13)–(15) | Voltage sensitivity matrices $\mathbf{S}_{VP}, \mathbf{S}_{VQ}$, $VSF_p$, $VLR_p$ | `src/network/voltage_sens.py` (`compute_voltage_sensitivity`) |
| Eqs. (16), (56)–(57) | Voltage-strength layer $VSI_p$ | `src/index/layers.py` (`compute_vsi`) |
| Eqs. (17)–(20) | Nonlinear DAE & linearized state-space $(\mathbf{A}, \mathbf{B}_u, \mathbf{B}_d, \mathbf{C}, \mathbf{D})$ | `src/dynamics/grid_dae.py`, `src/dynamics/small_signal.py` (`linearize_dae`) |
| Eqs. (21)–(22), (58)–(61) | Eigenvalues $\lambda_k$, damping ratios $\zeta_k$, $\zeta_{\min,p}$, $DSI_p$ | `src/dynamics/small_signal.py`, `src/index/layers.py` (`compute_dsi`) |
| Eqs. (23)–(24), (62)–(64) | Disturbance TF $\mathbf{G}_{zd}(s)$, Lyapunov $H_2$ norm $\|\mathbf{G}_{zd,p}\|_2$, $HSI_p$ | `src/dynamics/h2_norm.py`, `src/index/layers.py` (`compute_hsi`) |
| Eqs. (25)–(28), (65)–(67) | $dq$ impedances $\mathbf{Z}_{g,p}^{dq}(s), \mathbf{Z}_{c,p}^{dq}(s)$, minor-loop gain $\mathbf{L}_p(s)$, $\eta_{imp,p}$, $ISI_p$ | `src/dynamics/impedance.py`, `src/index/layers.py` (`compute_isi`) |
| Eqs. (29)–(31), (68) | SynCon fault contribution $S_{SC,c}^{Syn}$, effective $S_{SC,p}^{eff}$, $SCR_p^{eff}$, swing dynamics ($H_{SC}, D_{SC}$) | `src/network/short_circuit.py`, `src/dynamics/syncon.py` |
| Eqs. (32), (69)–(70) | SynCon support layer $SCI_p$ | `src/index/layers.py` (`compute_sci`) |
| Eqs. (33)–(35), (71)–(73) | Cyber-physical factors $\Psi_{PLL}, \Psi_\tau, \Psi_{cm}, \Psi_{dq}$ and $CSI_p$ | `src/index/layers.py` (`compute_csi`) |
| Eqs. (36)–(38), (75)–(77) | Normalization operators $\mathcal{N}^+(x), \mathcal{N}^-(x), \text{sat}(x)$ | `src/index/normalization.py` (`normalize_benefit`, `normalize_cost`, `sat`) |
| Eqs. (39)–(40), (50)–(52), (78)–(79) | Multidomain vector $\mathcal{D}_p$, weight vector $\mathbf{w}$, $ASC\text{-}DGSI_p$ | `src/index/aggregator.py` (`compute_asc_dgsi`, `fit_weights_*`) |
| Eqs. (41), (80) | Stability classification $\mathcal{C}_p \in \{\text{Secure, Acceptable, Marginal, Critical}\}$ | `src/index/aggregator.py` (`classify_score`) |
| Eqs. (42)–(47) | Operating & dynamic-security constraints (independent security gates) | `src/index/security_gates.py` (`evaluate_security_gates`) |
| Eq. (48) | Stability assessment objective $\Phi_p = 1 - ASC\text{-}DGSI_p$ | `src/index/aggregator.py` |
| Eq. (49) | Planning optimization $\max_{\mathbf{u}_{sup}} ASC\text{-}DGSI_p - \lambda_C C_{sup}$ | `src/index/planning.py` (`optimize_support`) |
| Eqs. (53)–(54) | Stage I weak-POI screening score $\Gamma_p$ and set $\mathcal{P}_{weak}$ | `src/network/screening.py` (`screen_pois`) |
| Eqs. (81)–(82) | Weakest-layer diagnosis $I_{\min,p}$ and corrective action $\mathcal{A}_p$ | `src/index/actions.py` (`recommend_action`) |
| Algorithm 1 | Full screening -> 8-layer -> rank -> action workflow | `src/index/pipeline.py` (`assess_system`, `assess_single_poi`) |

---

## 3. Table & Figure Mapping

| Artifact | Content | Generator Module |
|---|---|---|
| Table 3 | ASC–DGSI classification bands | `config/normalization.yaml`, `src/index/aggregator.py` |
| Table 4 & Table 13 | Layer actions & operator risk decision matrix | `config/actions.yaml`, `src/index/actions.py` |
| Table 5 | Module complexity tracking (runtime instrumentation) | `src/evaluation/metrics.py` |
| Table 6 | Cases C1–C6 definitions | `src/evaluation/case_studies.py` |
| Table 7 | Static, dynamic, impedance raw values & first 5 layers (C1–C6) | `src/evaluation/tables.py` (`build_table7`) |
| Table 8 | All 8 layers, reported vs equal-weight vs fitted-weight scores, class, weakest layer | `src/evaluation/tables.py` (`build_table8`) |
| Table 9 | SynCon sizing (0–300 Mvar), PLL (20 Hz vs 12 Hz), GFM at 90% IRES (incl. computed N/R $\|V_p\|$) | `src/evaluation/tables.py` (`build_table9`) |
| Table 10 | 7 methods accuracy, misclass, std, 95% CI, runtime, rank + P/R, confusion, Wilcoxon | `src/evaluation/tables.py` (`build_table10`) |
| Table 11 | Parameter sweeps & 5000-scenario MC uncertainty sensitivity | `src/evaluation/tables.py` (`build_table11`) |
| Table 12 | Single-layer ablation with weight renormalization on fixed labels/splits | `src/evaluation/tables.py` (`build_table12`) |
| Fig. 3 | Reported vs equal-weight vs fitted-weight ASC–DGSI bars (C1–C6) | `src/evaluation/figures.py` (`plot_fig3`) |
| Fig. 4 | Computed POI voltage $\|V_p\|$ vs IRES penetration (C1–C4, C5, C6) | `src/evaluation/figures.py` (`plot_fig4`) |
| Fig. 5 | Computed dominant eigenvalue migration (C1–C4, C5, C6) | `src/evaluation/figures.py` (`plot_fig5`) |
| Fig. 6 | Nonlinear time-domain $V_p(t)$ and $f(t)$ responses for C4–C6 | `src/evaluation/figures.py` (`plot_fig6`) |
| Fig. 7 | Computed minor-loop gain $L_p(j\omega)$ Bode magnitude & phase (C4–C6) | `src/evaluation/figures.py` (`plot_fig7`) |
| Fig. 8 | Computed Nyquist locus of $L_p(j\omega)$ with $(-1, j0)$ marker (C4–C6) | `src/evaluation/figures.py` (`plot_fig8`) |
| Fig. 9 | $SCR_{eff}$ vs ASC–DGSI across SynCon size & PLL retuning | `src/evaluation/figures.py` (`plot_fig9`) |
| Fig. 10 | 8-layer grouped bar chart for C4–C6 | `src/evaluation/figures.py` (`plot_fig10`) |
| Fig. 11 | Computed $\zeta_{\min}$ vs IRES penetration (C1–C4, C5, C6) | `src/evaluation/figures.py` (`plot_fig11`) |
| Fig. 12 | Classification accuracy horizontal bar comparison | `src/evaluation/figures.py` (`plot_fig12`) |

---

## 4. Phased Delivery & Verification Gates

1. **Phase 0 (Setup):** `pyproject.toml`, `Makefile`, configs (`paper_targets.yaml`, `normalization.yaml`, `labels.yaml`, `actions.yaml`, `system.yaml`, `calibration.yaml`), `src/config_loader.py`, `tests/test_no_hardcoded_results.py`.
2. **Phase 1 (Static Layer):** IEEE 39-bus modified weak POI, AC PF, Jacobian, $Z_{th}$, AFL/SCR/WSCR + IEC 60909 check, VSF/VLR, Stage I screening. Unit tests on hand-solvable 2-bus system.
3. **Phase 2 (Dynamic Models):** GFL, GFM, Hybrid, SynCon, reduced-network DAE, numerical linearization, eigenvalue/PF, Lyapunov $H_2$, $dq$ impedance + Nyquist, stiff nonlinear `solve_ivp`. Unit tests against `python-control` and analytical 2x2 impedance.
4. **Phase 3 (Synthetic Dataset & Independent Labels):** 5000 scenarios (30 batches) + `--fast` 500-scenario mode, independent physical time-domain labeling, timing of "Full EMT screening", synthetic PMU streams.
5. **Phase 4 (ASC–DGSI Pipeline):** Fixed normalization bounds, 8 layers, equal/fitted/entropy-AHP weights, security gates, weakest-layer actions, Eq. (49) planner.
6. **Phase 5 (Baselines & Stats):** 6 baselines with ordinal threshold fitting on train split, 30-batch evaluation, 95% CI, confusion matrix, Wilcoxon signed-rank test, runtime accounting.
7. **Phase 6 (Cases, Sweeps, Ablation, Figures):** C1–C6, Table 9, Table 11, Table 12, Figs. 3–12.
8. **Phase 7 (Calibration & Report):** Optuna calibration on training split only -> `config/calibrated.yaml`, full `reports/reproduction_report.md`.
9. **Phase 8 (FastAPI + WS Backend):** REST endpoints + WebSocket live PMU monitor.
10. **Phase 9 (React Frontend + Playwright):** All 5 views + dark/light mode + Playwright smoke test.
