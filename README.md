# ASC–DGSI: Multidomain Stability Assessment of Inverter-Based Renewable-Dominated Weak Grids

Full working Python reproduction of:
> Abhishek Bajirao Katkar & Ganesh Sampatrao Patil, *"Multidomain Stability Assessment of Inverter-Based Renewable-Dominated Weak Grids Using an AFL–SynCon–Cyber-Physical Dynamic Grid-Strength Index"* (`docs/Grid_Strength.pdf`).

> **Implementation Platform Note:** The original paper conducted its numerical evaluation in **MATLAB**. This reproduction is built completely in **Python 3.11** (`numpy`, `scipy`, `python-control`, `pandapower`, `numba`, `scikit-learn`, `optuna`, `matplotlib`, `FastAPI`) with an interactive **React + TypeScript + Vite + Tailwind + Recharts/Plotly** frontend.

## Integrity & Non-Circularity Guarantees
1. Every metric, table entry, figure point, and UI readout is **computed directly by running the power-flow, DAE, small-signal, $H_2$, $dq$-impedance, and nonlinear time-domain models**.
2. Paper values reside solely in `config/paper_targets.yaml` and are read exclusively by `src/config_loader.py` for calibration objectives and side-by-side comparison columns (`tests/test_no_hardcoded_results.py` enforces this).
3. Reference stability labels for the 5000 synthetic operating scenarios are derived independently from stiff nonlinear time-domain simulations (`scipy.integrate.solve_ivp`), never from ASC–DGSI or any of its 8 layers.

## Quickstart
```bash
# 1. Generate synthetic scenarios (use data-fast for 500 scenarios)
make data

# 2. Calibrate normalization bounds, sub-weights, and layer weights on training split
make calibrate

# 3. Run baselines, case studies C1-C6, ablation, tables, and figures
make evaluate

# 4. Generate reproduction audit report
make report

# 5. Run test suite
make test

# 6. Start backend API + frontend
make serve
cd frontend && npm run dev
```

See [docs/PLAN.md](docs/PLAN.md) and [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md) for full details.
