"""Stratified synthetic scenario generator across 30 batches (5000 default, 500 --fast)."""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config_loader import ROOT_DIR, load_calibration_config, load_system_config
from src.data_gen.labeling import label_scenario_independently
from src.data_gen.pmu_stream import generate_pmu_stream
from src.dynamics import CoupledPOIModel, analyze_impedance, compute_h2_norm, linearize_and_analyze
from src.network import (
    ScenarioConfig,
    build_modified_case39,
    compute_penetration_ratios,
    compute_short_circuit,
    compute_voltage_sensitivity,
    screen_pois,
    solve_powerflow,
)

PROCESSED_DIR = ROOT_DIR / "data" / "processed"


def sample_stratified_configs(n_scenarios: int = 5000, seed: int = 42, n_batches: int = 30) -> list[dict[str, Any]]:
    """Sample operating scenarios stratified across stability regimes and 30 batches."""
    samp = load_system_config()["sampling"]
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    # 4 stratified regimes to ensure strong representation of Secure, Acceptable, Marginal, Critical
    for idx in range(n_scenarios):
        batch_id = idx % n_batches
        stratum = ((idx // n_batches) + idx) % 4

        if stratum == 0:
            # Strong / low-IRES regime (mostly Secure / Acceptable)
            ires_pct = float(rng.uniform(25.0, 48.0))
            mode = str(rng.choice(["GFL", "HYB", "GFM"], p=samp["stratum_probs_0"]))
            syncon_mvar = float(rng.choice([0.0, 100.0, 200.0, 300.0], p=[0.50, 0.20, 0.15, 0.15]))
            pll_hz = float(rng.uniform(5.0, 16.0))
            delay_ms = float(rng.uniform(10.0, 55.0))
        elif stratum == 1:
            # Moderate / transitional regime (mostly Acceptable / Marginal)
            ires_pct = float(rng.uniform(45.0, 72.0))
            mode = str(rng.choice(["GFL", "HYB", "GFM"], p=samp["stratum_probs_1"]))
            syncon_mvar = float(rng.choice([0.0, 100.0, 200.0, 300.0, 350.0], p=samp["syncon_probs_1"]))
            pll_hz = float(rng.uniform(8.0, 22.0))
            delay_ms = float(rng.uniform(15.0, 95.0))
        elif stratum == 2:
            # High-IRES weak / mitigated regime (Acceptable / Marginal / Critical boundary)
            ires_pct = float(rng.uniform(70.0, 90.0))
            mode = str(rng.choice(["GFL", "HYB", "GFM"], p=samp["stratum_probs_2"]))
            syncon_mvar = float(rng.uniform(120.0, 350.0)) if rng.random() < 0.75 else 0.0
            pll_hz = float(rng.uniform(6.0, 22.0))
            delay_ms = float(rng.uniform(10.0, 110.0))
        else:
            # Severe ultra-weak / cyber-stressed regime (Marginal / Critical)
            ires_pct = float(rng.uniform(74.0, 90.0))
            mode = str(rng.choice(["GFL", "HYB", "GFM"], p=samp["stratum_probs_3"]))
            syncon_mvar = float(rng.choice([0.0, 50.0, 100.0], p=samp["syncon_probs_3"]))
            pll_hz = float(rng.uniform(14.0, 25.0))
            delay_ms = float(rng.uniform(35.0, 150.0))

        rows.append(
            {
                "scenario_id": idx,
                "batch_id": batch_id,
                "stratum": stratum,
                "ires_penetration_pct": ires_pct,
                "load_scale": float(rng.uniform(0.85, 1.15)),
                "line_impedance_scale": float(rng.uniform(float(samp["line_impedance_min"]), float(samp["line_impedance_max"]))),
                "ibr_output_scale": float(rng.uniform(0.80, 1.20)),
                "control_mode": mode,
                "pll_bw_hz": pll_hz,
                "delay_ms": delay_ms,
                "gfm_virtual_damping_pu": float(rng.uniform(0.10, 1.20)),
                "syncon_mvar": syncon_mvar,
                "syncon_avr_pss": bool(rng.random() < 0.85),
            }
        )
    return rows


def evaluate_single_scenario(spec: dict[str, Any]) -> dict[str, Any]:
    """Run static PF/SC/VS, dynamic DAE, small-signal, H2, impedance, and independent TD labeling."""
    sys_cfg = load_system_config()
    cfg = ScenarioConfig(
        ires_penetration_pct=spec["ires_penetration_pct"],
        load_scale=spec["load_scale"],
        line_impedance_scale=spec["line_impedance_scale"],
        ibr_output_scale=spec["ibr_output_scale"],
        control_mode=spec["control_mode"],
        pll_bw_hz=spec["pll_bw_hz"],
        delay_ms=spec["delay_ms"],
        gfm_virtual_damping_pu=spec["gfm_virtual_damping_pu"],
        syncon_mvar=spec["syncon_mvar"],
        syncon_avr_pss=spec["syncon_avr_pss"],
    )

    t_screen0 = time.perf_counter()
    net, meta = build_modified_case39(cfg)
    pf = solve_powerflow(net, meta)
    sc = compute_short_circuit(pf, meta)
    vs = compute_voltage_sensitivity(pf, meta)
    scr_res = screen_pois(sc, meta)
    t_static_s = time.perf_counter() - t_screen0

    p = meta.study_poi_bus_idx
    rho_sys, rho_local = compute_penetration_ratios(net, meta, sc.z_bus_sc_pu, p)
    poi_screen = next(item for item in scr_res.pois if item.bus_idx == p)

    t_dyn0 = time.perf_counter()
    model = CoupledPOIModel.from_operating_point(cfg, pf, sc, meta, rho_sys)
    ss_res = linearize_and_analyze(model)
    t_eig_s = time.perf_counter() - t_dyn0

    t_h20 = time.perf_counter()
    h2_res = compute_h2_norm(ss_res.A, ss_res.B_d, ss_res.C, ss_res.D_d)
    t_h2_s = time.perf_counter() - t_h20

    t_imp0 = time.perf_counter()
    imp_res = analyze_impedance(model)
    t_imp_s = time.perf_counter() - t_imp0

    # Baseline without SynCon for delta terms in SCI (Eq. 69)
    delta_scr = 0.0
    delta_zeta = 0.0
    delta_eta = 0.0
    delta_qsc_pu = 0.0
    if cfg.syncon_mvar > 0.0:
        cfg_no_sc = ScenarioConfig(
            ires_penetration_pct=cfg.ires_penetration_pct,
            load_scale=cfg.load_scale,
            line_impedance_scale=cfg.line_impedance_scale,
            ibr_output_scale=cfg.ibr_output_scale,
            control_mode=cfg.control_mode,
            pll_bw_hz=cfg.pll_bw_hz,
            delay_ms=cfg.delay_ms,
            gfm_virtual_damping_pu=cfg.gfm_virtual_damping_pu,
            syncon_mvar=0.0,
            syncon_avr_pss=False,
        )
        net0, meta0 = build_modified_case39(cfg_no_sc)
        pf0 = solve_powerflow(net0, meta0)
        sc0 = compute_short_circuit(pf0, meta0)
        rho0, _ = compute_penetration_ratios(net0, meta0, sc0.z_bus_sc_pu, meta0.study_poi_bus_idx)
        m0 = CoupledPOIModel.from_operating_point(cfg_no_sc, pf0, sc0, meta0, rho0)
        ss0 = linearize_and_analyze(m0)
        imp0 = analyze_impedance(m0)

        delta_scr = max(0.0, sc.scr[p] - sc0.scr[meta0.study_poi_bus_idx])
        delta_zeta = max(0.0, ss_res.zeta_min - ss0.zeta_min)
        delta_eta = max(0.0, imp_res.eta_imp - imp0.eta_imp)
        delta_qsc_pu = abs(meta.syncon_q_mvar) / max(cfg.syncon_mvar, 1.0)

    # Steady-state dq misalignment (increases under weak-grid angle spread in GFL)
    p_poi_pu = meta.ibr_bus_p_mw.get(p, 400.0) / meta.base_mva
    x_th_pu = abs(sc.z_th_pu[p].imag)
    dq_misalign = float(np.arctan2(p_poi_pu * x_th_pu, max(vs.v_pu[p] ** 2, 0.5)))
    if cfg.control_mode == "GFM":
        dq_misalign *= 0.25
    elif cfg.control_mode == "HYB":
        dq_misalign *= 0.60

    # Independent time-domain stability labeling
    lbl_res = label_scenario_independently(model)

    i_conv_pu = float(
        np.hypot(p_poi_pu, meta.ibr_bus_q_mvar.get(p, 0.0) / meta.base_mva)
        / max(vs.v_pu[p] * (meta.ibr_bus_s_mva.get(p, 800.0) / meta.base_mva), 1e-3)
    )

    cal_cfg = load_calibration_config()
    train_batches = int(cal_cfg.get("train_batches", 20))

    return {
        **spec,
        "is_train": bool(spec["batch_id"] < train_batches),
        "pf_converged": bool(pf.converged),
        "is_weak_poi": bool(poi_screen.is_weak),
        "gamma_p": float(poi_screen.gamma_p),
        "afl_gva": float(sc.afl_gva[p]),
        "scr": float(sc.scr[p]),
        "scr_eff": float(sc.scr[p]),
        "scr_eff_additive": float(sc.scr_eff_additive[p]),
        "wscr": float(sc.wscr[p]),
        "v_pu": float(vs.v_pu[p]),
        "vsf": float(vs.vsf_pu_per_100mw[p]),
        "vlr": float(vs.vlr[p]),
        "i_conv_pu": i_conv_pu,
        "zeta_min": float(ss_res.zeta_min),
        "max_real_part": float(ss_res.max_real_part),
        "is_small_signal_stable": bool(ss_res.is_stable),
        "h2_norm": float(h2_res.h2_norm) if h2_res.is_finite else float("inf"),
        "h2_is_finite": bool(h2_res.is_finite),
        "eta_imp": float(imp_res.eta_imp),
        "nyquist_passed": bool(imp_res.nyquist_passed),
        "nyquist_encirclements": int(imp_res.nyquist_encirclements),
        "delta_scr": float(delta_scr),
        "delta_zeta": float(delta_zeta),
        "delta_eta": float(delta_eta),
        "delta_qsc_pu": float(delta_qsc_pu),
        "dq_misalign_rad": float(dq_misalign),
        "rho_sys": float(rho_sys),
        "rho_local": float(rho_local),
        "f_nom_hz": float(sys_cfg["network"]["f_nom_hz"]),
        # Independent ground-truth time-domain label & waveform criteria
        "true_label": lbl_res.label,
        "td_max_v_dev_pu": lbl_res.worst_max_v_dev_pu,
        "td_v_min_pu": lbl_res.worst_v_min_pu,
        "td_v_max_pu": lbl_res.worst_v_max_pu,
        "td_settling_s": lbl_res.worst_settling_s,
        "td_obs_damping": lbl_res.worst_obs_damping,
        "td_max_freq_dev_hz": lbl_res.worst_freq_dev_hz,
        "td_max_rocof_hz_s": lbl_res.worst_rocof_hz_s,
        "td_isat_s": lbl_res.worst_isat_s,
        "td_max_pll_deg": lbl_res.worst_pll_deg,
        "td_diverged": bool(lbl_res.diverged),
        # Component timing records for Table 10
        "time_static_s": float(t_static_s),
        "time_eig_s": float(t_eig_s),
        "time_h2_s": float(t_h2_s),
        "time_imp_s": float(t_imp_s),
        "time_emt_s": float(lbl_res.emt_runtime_s),
    }


def generate_dataset(
    n_scenarios: int = 5000,
    seed: int = 42,
    workers: int | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Generate synthetic scenarios + independent labels and save to parquet."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_file = output_path or (PROCESSED_DIR / "scenarios.parquet")

    specs = sample_stratified_configs(n_scenarios=n_scenarios, seed=seed, n_batches=30)
    n_workers = workers if workers is not None else min(6, max(1, (os.cpu_count() or 2) - 1))

    t_start = time.perf_counter()
    if n_workers > 1 and n_scenarios >= 40:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            records = list(pool.map(evaluate_single_scenario, specs, chunksize=10))
    else:
        records = [evaluate_single_scenario(s) for s in specs]

    df = pd.DataFrame(records)
    df.to_parquet(out_file, index=False)
    elapsed = time.perf_counter() - t_start
    dist = df["true_label"].value_counts().to_dict()
    print(f"Generated {len(df)} scenarios in {elapsed:.1f}s -> {out_file}")
    print(f"Independent label distribution: {dist}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic ASC-DGSI benchmark dataset.")
    parser.add_argument("--n-scenarios", type=int, default=5000)
    parser.add_argument("--fast", action="store_true", help="Fast mode (500 scenarios)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    n = 500 if args.fast and args.n_scenarios == 5000 else args.n_scenarios
    generate_dataset(n_scenarios=n, seed=args.seed, workers=args.workers)
    generate_pmu_stream()


if __name__ == "__main__":
    main()
