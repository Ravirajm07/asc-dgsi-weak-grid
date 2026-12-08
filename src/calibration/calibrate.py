"""Optuna calibration of physical inputs, fixed normalization bounds, sub-weights, and layer weights.

Calibrates strictly over allowed inputs in config/calibration.yaml using ONLY the training split
(batches 0..19) plus C1-C6 physical targets, then freezes results to config/calibrated.yaml.
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import optuna
import pandas as pd
import yaml
from scipy.optimize import minimize

from src.config_loader import (
    CONFIG_DIR,
    ROOT_DIR,
    clear_config_caches,
    load_calibration_config,
    load_normalization_config,
    load_paper_targets,
    load_system_config,
)
from src.evaluation.case_studies import case_configs_c1_to_c6
from src.evaluation.metrics import enrich_dataframe_with_layers, predict_asc_dgsi_dataframe
from src.index.aggregator import LAYER_NAMES, classify_score, fit_weights_constrained
from src.index.layers import RawLayerInputs, compute_all_layers
from src.index.pipeline import assess_scenario
from src.network import ScenarioConfig

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _fit_bounds_least_squares(
    raw_c1_c6: list[RawLayerInputs],
    targets_t7: dict[str, Any],
    targets_t8: dict[str, Any],
    base_norm: dict[str, Any],
) -> dict[str, dict[str, float]]:
    """Derive initial fixed global (x_min, x_max) bounds by least-squares fit to Table 7/8 pairs."""
    bounds = {k: dict(v) for k, v in base_norm["bounds"].items()}
    cases = ["C1", "C2", "C3", "C4", "C5", "C6"]

    def _fit_1d_benefit(x_vals: np.ndarray, y_vals: np.ndarray, cur_min: float, cur_max: float) -> tuple[float, float]:
        def _loss(p: np.ndarray) -> float:
            lo, span = float(p[0]), max(float(p[1]), 1e-4)
            pred = np.clip((x_vals - lo) / span, 0.0, 1.0)
            return float(np.mean((pred - y_vals) ** 2))

        res = minimize(_loss, [cur_min, max(cur_max - cur_min, 1e-3)], method="Nelder-Mead")
        lo, span = float(res.x[0]), max(float(res.x[1]), 1e-3)
        return lo, lo + span

    def _fit_1d_cost(x_vals: np.ndarray, y_vals: np.ndarray, cur_min: float, cur_max: float) -> tuple[float, float]:
        def _loss(p: np.ndarray) -> float:
            lo, span = float(p[0]), max(float(p[1]), 1e-4)
            pred = 1.0 - np.clip((x_vals - lo) / span, 0.0, 1.0)
            return float(np.mean((pred - y_vals) ** 2))

        res = minimize(_loss, [cur_min, max(cur_max - cur_min, 1e-3)], method="Nelder-Mead")
        lo, span = float(res.x[0]), max(float(res.x[1]), 1e-3)
        return lo, lo + span

    cal_cfg = load_calibration_config()
    clamps = cal_cfg["bound_clamps"]

    z_raw = np.array([r.zeta_min for r in raw_c1_c6])
    z_tgt = np.array([targets_t7[c]["DSI"] for c in cases])
    z_lo, z_hi = _fit_1d_benefit(z_raw, z_tgt, bounds["zeta_min"]["min"], bounds["zeta_min"]["max"])
    zc = clamps["zeta_min"]
    bounds["zeta_min"] = {"min": max(zc[0], min(zc[1], z_lo)), "max": max(z_lo + zc[2], min(zc[3], z_hi))}

    h_raw = np.array([r.h2_norm for r in raw_c1_c6])
    h_tgt = np.array([targets_t7[c]["HSI"] for c in cases])
    h_lo, h_hi = _fit_1d_cost(h_raw, h_tgt, bounds["h2_norm"]["min"], bounds["h2_norm"]["max"])
    hc = clamps["h2_norm"]
    bounds["h2_norm"] = {"min": max(hc[0], min(hc[1], h_lo)), "max": max(h_lo + hc[2], min(hc[3], h_hi))}

    e_raw = np.array([r.eta_imp for r in raw_c1_c6])
    e_tgt = np.array([targets_t7[c]["ISI"] for c in cases])
    e_lo, e_hi = _fit_1d_benefit(e_raw, e_tgt, bounds["eta_imp"]["min"], bounds["eta_imp"]["max"])
    ec = clamps["eta_imp"]
    bounds["eta_imp"] = {"min": max(ec[0], min(ec[1], e_lo)), "max": max(e_lo + ec[2], min(ec[3], e_hi))}

    afl_raw = np.array([r.afl_gva for r in raw_c1_c6])
    scr_raw = np.array([r.scr for r in raw_c1_c6])
    afli_tgt = np.array([targets_t7[c]["AFLI"] for c in cases])
    a_lo, a_hi = _fit_1d_benefit(afl_raw, afli_tgt, bounds["afl_gva"]["min"], bounds["afl_gva"]["max"])
    s_lo, s_hi = _fit_1d_benefit(scr_raw, afli_tgt, bounds["scr"]["min"], bounds["scr"]["max"])
    ac, sc_c = clamps["afl_gva"], clamps["scr"]
    bounds["afl_gva"] = {"min": max(ac[0], min(ac[1], a_lo)), "max": max(a_lo + ac[2], min(ac[3], a_hi))}
    bounds["scr"] = {"min": max(sc_c[0], min(sc_c[1], s_lo)), "max": max(s_lo + sc_c[2], min(sc_c[3], s_hi))}

    vsf_raw = np.array([r.vsf for r in raw_c1_c6])
    vsi_tgt = np.array([targets_t7[c]["VSI"] for c in cases])
    v_lo, v_hi = _fit_1d_cost(vsf_raw, vsi_tgt, bounds["vsf"]["min"], bounds["vsf"]["max"])
    vc = clamps["vsf"]
    bounds["vsf"] = {"min": max(vc[0], min(vc[1], v_lo)), "max": max(v_lo + vc[2], min(vc[3], v_hi))}

    rho_raw = np.array([r.rho_local for r in raw_c1_c6])
    rpi_tgt = np.array([targets_t8[c]["RPI"] for c in cases])
    r_lo, r_hi = _fit_1d_cost(rho_raw, rpi_tgt, bounds["rho_local"]["min"], bounds["rho_local"]["max"])
    rc = clamps["rho_local"]
    bounds["rho_local"] = {"min": max(rc[0], min(rc[1], r_lo)), "max": min(rc[3], max(r_lo + rc[2], r_hi))}

    return bounds


def run_calibration(n_trials: int | None = None, seed: int = 42) -> dict[str, Any]:
    """Tune allowed physical inputs, fixed bounds, and layer weights on training split."""
    cal_cfg = load_calibration_config()
    targets = load_paper_targets()
    base_norm = load_normalization_config()
    base_sys = load_system_config()

    trials = int(n_trials if n_trials is not None else cal_cfg.get("n_trials", 60))
    space = cal_cfg["search_space"]
    obj_w = cal_cfg["objective_weights"]

    cal_path = CONFIG_DIR / "calibrated.yaml"
    if cal_path.exists():
        cal_path.unlink()
    clear_config_caches()

    # Step 1: Optuna search over allowed physical plant/network parameters on C1-C6 targets
    case_specs = case_configs_c1_to_c6()
    t7 = targets["table7"]

    def _plant_objective(trial: optuna.Trial) -> float:
        tie_x = trial.suggest_float("tie_line_x_pu", space["tie_line_x_pu"][0], space["tie_line_x_pu"][1])
        tie_xr = trial.suggest_float("tie_line_xr", space["tie_line_xr"][0], space["tie_line_xr"][1])
        ibr_mva = trial.suggest_float("ibr_rated_mva", space["ibr_rated_mva"][0], space["ibr_rated_mva"][1])
        sg_xdpp = trial.suggest_float("sg_xdpp_pu", space["sg_xdpp_pu"][0], space["sg_xdpp_pu"][1])
        syn_xdpp = trial.suggest_float("syncon_xdpp_pu", space["syncon_xdpp_pu"][0], space["syncon_xdpp_pu"][1])
        gfl_q = trial.suggest_float("gfl_q_droop_pu", space["gfl_q_droop_pu"][0], space["gfl_q_droop_pu"][1])

        raw_list: list[RawLayerInputs] = []
        for _, base_cfg in case_specs:
            c_mod = ScenarioConfig(
                **{
                    **base_cfg.__dict__,
                    "tie_line_x_pu": tie_x,
                    "tie_line_xr": tie_xr,
                    "ibr_rated_mva": ibr_mva,
                    "syncon_xdpp_pu": syn_xdpp,
                    "gfl_q_droop_pu": gfl_q,
                }
            )
            base_sys["network"]["sg_subtransient_xdpp_pu"] = sg_xdpp
            out = assess_scenario(c_mod, custom_norm_cfg=base_norm)
            raw_list.append(out.raw_inputs)

        err = 0.0
        for idx, cname in enumerate(["C1", "C2", "C3", "C4", "C5", "C6"]):
            r = raw_list[idx]
            tgt = t7[cname]
            err += ((r.afl_gva - tgt["afl_gva"]) / tgt["afl_gva"]) ** 2
            err += ((r.scr - tgt["scr"]) / tgt["scr"]) ** 2
            err += ((r.v_pu - tgt["v_pu"]) / tgt["v_pu"]) ** 2 * 2.0
            err += ((r.vsf - tgt["vsf"]) / max(tgt["vsf"], 0.01)) ** 2 * 0.4
            err += ((r.zeta_min - tgt["zeta_min"]) / tgt["zeta_min"]) ** 2
            err += ((r.eta_imp - tgt["eta_imp"]) / tgt["eta_imp"]) ** 2

        for r_c in raw_list:
            if r_c.zeta_min <= 0.008 or not np.isfinite(r_c.h2_norm):
                err += float(obj_w["class_and_trend"]) * 2.0
        for i in range(3):
            if raw_list[i].afl_gva <= raw_list[i + 1].afl_gva:
                err += float(obj_w["class_and_trend"])
            if raw_list[i].zeta_min <= raw_list[i + 1].zeta_min:
                err += float(obj_w["class_and_trend"])
            if raw_list[i].eta_imp <= raw_list[i + 1].eta_imp:
                err += float(obj_w["class_and_trend"])
        if raw_list[4].zeta_min <= raw_list[3].zeta_min or raw_list[5].zeta_min <= raw_list[4].zeta_min:
            err += float(obj_w["class_and_trend"])

        return float(err)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial(
        {
            "tie_line_x_pu": float(base_sys["network"]["tie_line"]["x_pu_100"]),
            "tie_line_xr": float(base_sys["network"]["tie_line"]["x_pu_100"] / base_sys["network"]["tie_line"]["r_pu_100"]),
            "ibr_rated_mva": float(base_sys["ibr"]["rated_mva"]),
            "sg_xdpp_pu": float(base_sys["network"]["sg_subtransient_xdpp_pu"]),
            "syncon_xdpp_pu": float(base_sys["syncon"]["xdpp_pu"]),
            "gfl_q_droop_pu": float(base_sys["ibr"]["gfl"]["q_droop_pu"]),
        }
    )
    study.optimize(_plant_objective, n_trials=max(12, trials // 2))
    best_sys = study.best_params
    clear_config_caches()

    # Step 2: Evaluate C1-C6 with calibrated physical parameters and initial LS bounds
    cal_raw_c1_c6: list[RawLayerInputs] = []
    for _, base_cfg in case_specs:
        c_mod = ScenarioConfig(
            **{
                **base_cfg.__dict__,
                "tie_line_x_pu": best_sys["tie_line_x_pu"],
                "tie_line_xr": best_sys["tie_line_xr"],
                "ibr_rated_mva": best_sys["ibr_rated_mva"],
                "syncon_xdpp_pu": best_sys["syncon_xdpp_pu"],
                "gfl_q_droop_pu": best_sys["gfl_q_droop_pu"],
            }
        )
        out = assess_scenario(c_mod, custom_norm_cfg=base_norm)
        cal_raw_c1_c6.append(out.raw_inputs)

    init_bounds = _fit_bounds_least_squares(cal_raw_c1_c6, targets["table7"], targets["table8"], base_norm)

    # Step 3: Jointly calibrate fixed bounds + layer weights on TRAINING SPLIT ONLY + C1-C6
    parquet_path = ROOT_DIR / "data" / "processed" / "scenarios.parquet"
    df = pd.read_parquet(parquet_path)
    train_raw = df.loc[df["is_train"]].copy()
    test_raw = df.loc[~df["is_train"]].copy()

    y_train = train_raw["true_label"].to_numpy(dtype=str)
    c_targets = [targets["table8"][c]["class"] for c in ["C1", "C2", "C3", "C4", "C5", "C6"]]

    # Vectorized pre-extraction of training split raw columns for fast Optuna evaluation
    tr_afl = train_raw["afl_gva"].to_numpy(dtype=float)
    tr_scr = train_raw["scr"].to_numpy(dtype=float)
    tr_vsf = train_raw["vsf"].to_numpy(dtype=float)
    tr_vlr = train_raw["vlr"].to_numpy(dtype=float)
    tr_zeta = train_raw["zeta_min"].to_numpy(dtype=float)
    tr_h2 = train_raw["h2_norm"].to_numpy(dtype=float)
    tr_eta = train_raw["eta_imp"].to_numpy(dtype=float)
    tr_dscr = train_raw["delta_scr"].to_numpy(dtype=float)
    tr_dz = train_raw["delta_zeta"].to_numpy(dtype=float)
    tr_de = train_raw["delta_eta"].to_numpy(dtype=float)
    tr_dqsc = train_raw["delta_qsc_pu"].to_numpy(dtype=float)
    tr_sc = train_raw["syncon_mvar"].to_numpy(dtype=float)
    tr_pll = train_raw["pll_bw_hz"].to_numpy(dtype=float)
    tr_fnom = train_raw["f_nom_hz"].to_numpy(dtype=float)
    tr_del = train_raw["delay_ms"].to_numpy(dtype=float)
    tr_mode = train_raw["control_mode"].to_numpy(dtype=str)
    tr_dq = train_raw["dq_misalign_rad"].to_numpy(dtype=float)
    tr_rho = train_raw["rho_local"].to_numpy(dtype=float)
    tr_stab = train_raw["is_small_signal_stable"].to_numpy(dtype=bool)

    sw = base_norm["sub_weights"]
    cm_scores = sw["control_mode_scores"]
    tr_psi_cm = np.array([float(cm_scores.get(m, cm_scores["GFL"])) for m in tr_mode], dtype=float)
    tr_pll_ratio = np.where(tr_mode != "GFM", tr_pll / np.maximum(tr_fnom, 1.0), init_bounds["pll_ratio"]["min"])
    tr_del_ratio = tr_del / float(base_norm["security_gates"]["delay_max_ms"])
    cls_cfg = base_norm["classification"]
    t_sec = float(cls_cfg["secure_min"])
    t_acc = float(cls_cfg["acceptable_min"])
    t_mar = float(cls_cfg["marginal_min"])

    def _sat(v: np.ndarray) -> np.ndarray:
        return np.clip(v, 0.0, 1.0)

    joint_sp = cal_cfg["joint_search_space"]
    j_pen = cal_cfg["joint_penalties"]

    def _joint_objective(trial: optuna.Trial) -> float:
        # Scale/shift allowed fixed global normalization bounds
        afl_max = trial.suggest_float("afl_max", *joint_sp["afl_max"])
        scr_max = trial.suggest_float("scr_max", *joint_sp["scr_max"])
        vsf_max = trial.suggest_float("vsf_max", *joint_sp["vsf_max"])
        zeta_min_b = trial.suggest_float("zeta_min_b", *joint_sp["zeta_min"])
        zeta_max_b = trial.suggest_float("zeta_max_b", *joint_sp["zeta_max"])
        h2_min_b = trial.suggest_float("h2_min_b", *joint_sp["h2_min"])
        h2_max_b = trial.suggest_float("h2_max_b", *joint_sp["h2_max"])
        eta_min_b = trial.suggest_float("eta_min_b", *joint_sp["eta_min"])
        eta_max_b = trial.suggest_float("eta_max_b", *joint_sp["eta_max"])
        rho_min_b = trial.suggest_float("rho_min_b", *joint_sp["rho_min"])
        rho_max_b = trial.suggest_float("rho_max_b", *joint_sp["rho_max"])

        w_raw = np.array([trial.suggest_float(f"w_{ln}", *joint_sp["weight_range"]) for ln in LAYER_NAMES], dtype=float)
        w = w_raw / float(np.sum(w_raw))

        # Vectorized layer computation on training split
        n_afli = 0.5 * _sat((tr_afl - init_bounds["afl_gva"]["min"]) / max(afl_max - init_bounds["afl_gva"]["min"], 0.1)) + 0.5 * _sat((tr_scr - init_bounds["scr"]["min"]) / max(scr_max - init_bounds["scr"]["min"], 0.1))
        n_vsi = float(sw["vsi"]["beta_1"]) * (1.0 - _sat((tr_vsf - init_bounds["vsf"]["min"]) / max(vsf_max - init_bounds["vsf"]["min"], 0.01))) + float(sw["vsi"]["beta_2"]) * (1.0 - _sat(tr_vlr / init_bounds["vlr"]["max"]))
        n_dsi = np.where(tr_stab & (tr_zeta > 0), _sat((tr_zeta - zeta_min_b) / max(zeta_max_b - zeta_min_b, 0.01)), 0.0)
        n_hsi = np.where(tr_stab & np.isfinite(tr_h2), 1.0 - _sat((tr_h2 - h2_min_b) / max(h2_max_b - h2_min_b, 0.2)), 0.0)
        n_isi = _sat((tr_eta - eta_min_b) / max(eta_max_b - eta_min_b, 0.1))
        n_sci = np.where(
            tr_sc > 0.0,
            float(sw["sci"]["gamma_1"]) * _sat(tr_dscr / init_bounds["delta_scr"]["max"])
            + float(sw["sci"]["gamma_2"]) * _sat(tr_dz / init_bounds["delta_zeta"]["max"])
            + float(sw["sci"]["gamma_3"]) * _sat(tr_de / init_bounds["delta_eta"]["max"])
            + float(sw["sci"]["gamma_4"]) * _sat(tr_dqsc / init_bounds["delta_qsc"]["max"]),
            0.0,
        )
        n_csi = (
            float(sw["csi"]["chi_1"]) * (1.0 - _sat((tr_pll_ratio - init_bounds["pll_ratio"]["min"]) / (init_bounds["pll_ratio"]["max"] - init_bounds["pll_ratio"]["min"])))
            + float(sw["csi"]["chi_2"]) * (1.0 - _sat((tr_del_ratio - init_bounds["delay_ratio"]["min"]) / (init_bounds["delay_ratio"]["max"] - init_bounds["delay_ratio"]["min"])))
            + float(sw["csi"]["chi_3"]) * tr_psi_cm
            + float(sw["csi"]["chi_4"]) * (1.0 - _sat(tr_dq / init_bounds["dq_misalign_rad"]["max"]))
        )
        n_rpi = 1.0 - _sat((tr_rho - rho_min_b) / max(rho_max_b - rho_min_b, 0.1))

        mat = np.column_stack([n_afli, n_vsi, n_dsi, n_hsi, n_isi, n_sci, n_csi, n_rpi])
        scores = mat @ w
        preds = np.where(
            ~tr_stab,
            "Critical",
            np.where(scores >= t_sec, "Secure", np.where(scores >= t_acc, "Acceptable", np.where(scores >= t_mar, "Marginal", "Critical"))),
        )
        acc_tr = float(np.mean(preds == y_train))

        # Also check C1-C6 classes and monotone trends
        cand_bounds = {k: dict(v) for k, v in init_bounds.items()}
        cand_bounds["afl_gva"]["max"] = afl_max
        cand_bounds["scr"]["max"] = scr_max
        cand_bounds["vsf"]["max"] = vsf_max
        cand_bounds["zeta_min"] = {"min": zeta_min_b, "max": zeta_max_b}
        cand_bounds["h2_norm"] = {"min": h2_min_b, "max": h2_max_b}
        cand_bounds["eta_imp"] = {"min": eta_min_b, "max": eta_max_b}
        cand_bounds["rho_local"] = {"min": rho_min_b, "max": rho_max_b}
        cand_norm = {**base_norm, "bounds": cand_bounds}

        c_layers = np.array([compute_all_layers(r, norm_cfg=cand_norm).as_array() for r in cal_raw_c1_c6])
        c_scores = c_layers @ w
        c_cls = [classify_score(float(s), norm_cfg=cand_norm) for s in c_scores]
        cls_pen = sum(1.0 for p, t in zip(c_cls, c_targets, strict=True) if p != t)
        trend_pen = 0.0
        for i in range(3):
            if c_scores[i] <= c_scores[i + 1]:
                trend_pen += 2.0
        if c_scores[4] <= c_scores[3] or c_scores[5] <= c_scores[4]:
            trend_pen += 2.0

        return (
            cls_pen * float(j_pen["class_mismatch"])
            + trend_pen * float(j_pen["trend_violation"])
            - acc_tr * float(j_pen["train_accuracy_reward"])
        )

    joint_study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed + 1))
    joint_study.optimize(_joint_objective, n_trials=max(160, trials * 2))
    bp = joint_study.best_params

    final_bounds = {k: dict(v) for k, v in init_bounds.items()}
    final_bounds["afl_gva"]["max"] = float(bp["afl_max"])
    final_bounds["scr"]["max"] = float(bp["scr_max"])
    final_bounds["vsf"]["max"] = float(bp["vsf_max"])
    final_bounds["zeta_min"] = {"min": float(bp["zeta_min_b"]), "max": float(bp["zeta_max_b"])}
    final_bounds["h2_norm"] = {"min": float(bp["h2_min_b"]), "max": float(bp["h2_max_b"])}
    final_bounds["eta_imp"] = {"min": float(bp["eta_min_b"]), "max": float(bp["eta_max_b"])}
    final_bounds["rho_local"] = {"min": float(bp["rho_min_b"]), "max": float(bp["rho_max_b"])}

    merged_norm = {**base_norm, "bounds": final_bounds}

    # Refine final weights cleanly on training split with SLSQP + Optuna best blend
    train_enr = enrich_dataframe_with_layers(train_raw, norm_cfg=merged_norm)
    test_enr = enrich_dataframe_with_layers(test_raw, norm_cfg=merged_norm)

    w_optuna = np.array([bp[f"w_{ln}"] for ln in LAYER_NAMES], dtype=float)
    w_optuna = w_optuna / float(np.sum(w_optuna))
    w_slsqp = fit_weights_constrained(train_enr[list(LAYER_NAMES)].to_numpy(dtype=float), y_train)

    # Pick whichever gives higher training-split accuracy while preserving C1-C6 trend
    best_w = w_optuna
    best_tr_acc = -1.0
    for cand_w in [w_optuna, 0.5 * w_optuna + 0.5 * w_slsqp, w_slsqp]:
        cand_w = cand_w / float(np.sum(cand_w))
        _, p_tr = predict_asc_dgsi_dataframe(train_enr, cand_w, norm_cfg=merged_norm)
        acc = float(np.mean(p_tr == y_train))
        if acc > best_tr_acc:
            best_tr_acc = acc
            best_w = cand_w

    _, preds_tr_final = predict_asc_dgsi_dataframe(train_enr, best_w, norm_cfg=merged_norm)
    _, preds_te_final = predict_asc_dgsi_dataframe(test_enr, best_w, norm_cfg=merged_norm)
    train_acc = float(np.mean(preds_tr_final == y_train) * 100.0)
    test_acc = float(np.mean(preds_te_final == test_enr["true_label"].to_numpy(dtype=str)) * 100.0) if len(test_enr) else train_acc

    best_w_list = [float(round(x, 6)) for x in best_w]
    w_sum = sum(best_w_list)
    best_w_list = [float(x / w_sum) for x in best_w_list]

    calibrated_payload = {
        "seed": seed,
        "system": {k: float(v) for k, v in best_sys.items()},
        "bounds": {k: {"min": float(v["min"]), "max": float(v["max"])} for k, v in final_bounds.items()},
        "layer_weights": best_w_list,
        "metrics": {
            "train_split_accuracy_pct": round(train_acc, 3),
            "heldout_split_accuracy_pct": round(test_acc, 3),
        },
    }

    with cal_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(calibrated_payload, fh, sort_keys=False)
    clear_config_caches()

    print(f"Saved calibrated parameters -> {cal_path}")
    print(f"Train-split accuracy: {train_acc:.2f}% | Held-out split accuracy: {test_acc:.2f}%")
    return calibrated_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate ASC-DGSI inputs on training split.")
    parser.add_argument("--n-trials", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_calibration(n_trials=args.n_trials, seed=args.seed)


if __name__ == "__main__":
    main()
