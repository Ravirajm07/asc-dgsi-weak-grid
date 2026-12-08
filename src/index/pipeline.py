"""Algorithm 1: End-to-end ASC-DGSI assessment pipeline for single POI or system-wide screening."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.config_loader import load_system_config
from src.dynamics import (
    CoupledPOIModel,
    H2NormResult,
    ImpedanceResult,
    SmallSignalResult,
    TimeDomainResult,
    analyze_impedance,
    compute_h2_norm,
    linearize_and_analyze,
    simulate_disturbance,
)
from src.index.actions import ActionRecommendation, recommend_action
from src.index.aggregator import classify_score, compute_asc_dgsi, get_weight_vector
from src.index.layers import (
    LayerScores,
    RawLayerInputs,
    compute_all_layers,
    get_effective_norm_config,
)
from src.index.security_gates import SecurityGateStatus, evaluate_security_gates
from src.network import (
    NetworkMeta,
    PowerFlowResult,
    ScenarioConfig,
    ScreeningResult,
    ShortCircuitResult,
    VoltageSensitivityResult,
    build_modified_case39,
    compute_penetration_ratios,
    compute_short_circuit,
    compute_voltage_sensitivity,
    screen_pois,
    solve_powerflow,
)


@dataclass
class AssessmentOutput:
    cfg: ScenarioConfig
    pf: PowerFlowResult
    sc: ShortCircuitResult
    vs: VoltageSensitivityResult
    screening: ScreeningResult
    meta: NetworkMeta
    ss: SmallSignalResult
    h2: H2NormResult
    impedance: ImpedanceResult
    raw_inputs: RawLayerInputs
    layers: LayerScores
    asc_dgsi: float
    asc_dgsi_equal: float
    asc_dgsi_entropy: float
    class_name: str
    security_gates: SecurityGateStatus
    action: ActionRecommendation
    time_domain: TimeDomainResult | None
    runtime_s: float
    weights_used: list[float]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "afl_gva": self.raw_inputs.afl_gva,
            "scr": self.raw_inputs.scr,
            "scr_eff": self.raw_inputs.scr,
            "wscr": self.raw_inputs.wscr,
            "v_pu": self.raw_inputs.v_pu,
            "vsf": self.raw_inputs.vsf,
            "vlr": self.raw_inputs.vlr,
            "zeta_min": self.raw_inputs.zeta_min,
            "h2_norm": self.raw_inputs.h2_norm,
            "eta_imp": self.raw_inputs.eta_imp,
            "rho_local": self.raw_inputs.rho_local,
            "layers": self.layers.as_dict(),
            "asc_dgsi": self.asc_dgsi,
            "asc_dgsi_equal": self.asc_dgsi_equal,
            "asc_dgsi_entropy": self.asc_dgsi_entropy,
            "class_name": self.class_name,
            "weakest_layer": self.action.weakest_layer,
            "recommended_action": self.action.recommended_action,
            "security_gates_passed": self.security_gates.all_passed,
            "failed_gates": self.security_gates.failed_checks,
            "runtime_s": self.runtime_s,
        }


def assess_scenario(
    cfg: ScenarioConfig,
    weight_scheme: str = "fitted",
    custom_weights: list[float] | np.ndarray | None = None,
    custom_norm_cfg: dict | None = None,
    include_time_domain: bool = False,
) -> AssessmentOutput:
    """Execute complete Algorithm 1 workflow for a given scenario configuration."""
    t0 = time.perf_counter()
    sys_cfg = load_system_config()
    norm_cfg = custom_norm_cfg or get_effective_norm_config()

    net, meta = build_modified_case39(cfg)
    pf = solve_powerflow(net, meta)
    sc = compute_short_circuit(pf, meta, scr_override=cfg.scr_override)
    vs = compute_voltage_sensitivity(pf, meta)
    screening = screen_pois(sc, meta)

    p = meta.study_poi_bus_idx
    rho_sys, rho_local = compute_penetration_ratios(net, meta, sc.z_bus_sc_pu, p)
    model = CoupledPOIModel.from_operating_point(cfg, pf, sc, meta, rho_sys)
    ss = linearize_and_analyze(model)
    h2 = compute_h2_norm(ss.A, ss.B_d, ss.C, ss.D_d)
    imp = analyze_impedance(model)

    # Pre-SynCon baseline for SCI (Eq. 69)
    delta_scr = 0.0
    delta_zeta = 0.0
    delta_eta = 0.0
    delta_qsc_pu = 0.0
    if cfg.syncon_mvar > 0.0:
        cfg0 = ScenarioConfig(
            ires_penetration_pct=cfg.ires_penetration_pct,
            load_scale=cfg.load_scale,
            line_impedance_scale=cfg.line_impedance_scale,
            ibr_output_scale=cfg.ibr_output_scale,
            ibr_rated_mva=cfg.ibr_rated_mva,
            tie_line_x_pu=cfg.tie_line_x_pu,
            tie_line_xr=cfg.tie_line_xr,
            scr_override=cfg.scr_override,
            control_mode=cfg.control_mode,
            pll_bw_hz=cfg.pll_bw_hz,
            current_loop_bw_hz=cfg.current_loop_bw_hz,
            delay_ms=cfg.delay_ms if cfg.delay_ms is not None else float(sys_cfg["ibr"]["gfl"]["delay_ms"]),
            gfm_virtual_inertia_s=cfg.gfm_virtual_inertia_s,
            gfm_virtual_damping_pu=cfg.gfm_virtual_damping_pu,
            gfm_virtual_x_pu=cfg.gfm_virtual_x_pu,
            gfl_q_droop_pu=cfg.gfl_q_droop_pu,
            hybrid_gfm_share=cfg.hybrid_gfm_share,
            syncon_mvar=0.0,
            syncon_avr_pss=False,
            study_poi_name=cfg.study_poi_name,
        )
        net0, meta0 = build_modified_case39(cfg0)
        pf0 = solve_powerflow(net0, meta0)
        sc0 = compute_short_circuit(pf0, meta0, scr_override=cfg.scr_override)
        rho0, _ = compute_penetration_ratios(net0, meta0, sc0.z_bus_sc_pu, meta0.study_poi_bus_idx)
        m0 = CoupledPOIModel.from_operating_point(cfg0, pf0, sc0, meta0, rho0)
        ss0 = linearize_and_analyze(m0)
        imp0 = analyze_impedance(m0)

        delta_scr = max(0.0, sc.scr[p] - sc0.scr[meta0.study_poi_bus_idx])
        delta_zeta = max(0.0, ss.zeta_min - ss0.zeta_min)
        delta_eta = max(0.0, imp.eta_imp - imp0.eta_imp)
        delta_qsc_pu = abs(meta.syncon_q_mvar) / max(cfg.syncon_mvar, 1.0)

    p_poi_pu = meta.ibr_bus_p_mw.get(p, 400.0) / meta.base_mva
    x_th_pu = abs(sc.z_th_pu[p].imag)
    dq_misalign = float(np.arctan2(p_poi_pu * x_th_pu, max(vs.v_pu[p] ** 2, 0.5)))
    if cfg.control_mode == "GFM":
        dq_misalign *= 0.25
    elif cfg.control_mode == "HYB":
        dq_misalign *= 0.60

    delay_eff = float(
        cfg.delay_ms
        if cfg.delay_ms is not None
        else sys_cfg["ibr"]["gfm" if cfg.control_mode == "GFM" else "gfl"]["delay_ms"]
    )
    delay_max = float(norm_cfg["security_gates"]["delay_max_ms"])

    raw = RawLayerInputs(
        afl_gva=float(sc.afl_gva[p]),
        scr=float(sc.scr[p]),
        wscr=float(sc.wscr[p]),
        v_pu=float(vs.v_pu[p]),
        vsf=float(vs.vsf_pu_per_100mw[p]),
        vlr=float(vs.vlr[p]),
        zeta_min=float(ss.zeta_min),
        h2_norm=float(h2.h2_norm) if h2.is_finite else float("inf"),
        eta_imp=float(imp.eta_imp),
        delta_scr=float(delta_scr),
        delta_zeta=float(delta_zeta),
        delta_eta=float(delta_eta),
        delta_qsc_pu=float(delta_qsc_pu),
        syncon_mvar=float(cfg.syncon_mvar),
        pll_bw_hz=float(cfg.pll_bw_hz),
        f_nom_hz=float(meta.f_nom_hz),
        delay_ms=delay_eff,
        delay_max_ms=delay_max,
        control_mode=cfg.control_mode,
        dq_misalign_rad=dq_misalign,
        rho_local=float(rho_local),
        is_small_signal_stable=bool(ss.is_stable),
    )

    layers = compute_all_layers(raw, norm_cfg=norm_cfg)
    w_main = get_weight_vector(weight_scheme, custom_weights)
    w_eq = get_weight_vector("equal")
    w_ent = get_weight_vector("entropy")

    score_main = compute_asc_dgsi(layers, w_main)
    score_eq = compute_asc_dgsi(layers, w_eq)
    score_ent = compute_asc_dgsi(layers, w_ent)
    class_name = classify_score(score_main, norm_cfg=norm_cfg)

    i_conv_pu = float(
        np.hypot(p_poi_pu, meta.ibr_bus_q_mvar.get(p, 0.0) / meta.base_mva)
        / max(vs.v_pu[p] * (meta.ibr_bus_s_mva.get(p, 800.0) / meta.base_mva), 1e-3)
    )
    gates = evaluate_security_gates(
        v_pu=raw.v_pu,
        i_conv_pu=i_conv_pu,
        is_small_signal_stable=ss.is_stable,
        zeta_min=ss.zeta_min,
        eta_imp=imp.eta_imp,
        nyquist_passed=imp.nyquist_passed,
        scr_eff=raw.scr,
        delay_ms=delay_eff,
    )
    action = recommend_action(
        class_name=class_name,
        layers=layers,
        syncon_mvar=cfg.syncon_mvar,
        delta_scr=delta_scr,
        delta_zeta=delta_zeta,
        delta_eta=delta_eta,
    )
    runtime_s = time.perf_counter() - t0

    td = simulate_disturbance(model, disturbance_type=cfg.disturbance_type) if include_time_domain else None

    return AssessmentOutput(
        cfg=cfg,
        pf=pf,
        sc=sc,
        vs=vs,
        screening=screening,
        meta=meta,
        ss=ss,
        h2=h2,
        impedance=imp,
        raw_inputs=raw,
        layers=layers,
        asc_dgsi=score_main,
        asc_dgsi_equal=score_eq,
        asc_dgsi_entropy=score_ent,
        class_name=class_name,
        security_gates=gates,
        action=action,
        time_domain=td,
        runtime_s=runtime_s,
        weights_used=w_main.tolist(),
    )
