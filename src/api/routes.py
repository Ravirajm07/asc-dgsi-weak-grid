"""FastAPI REST endpoints (/api/assess, /api/screen, /api/plan, /api/results/{table_id})."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from src.api.schemas import AssessRequest, AssessResponse, PlanRequest, ScreenRequest
from src.config_loader import ROOT_DIR, load_actions_config, load_paper_targets
from src.evaluation.tables import build_all_tables
from src.index.layers import get_effective_norm_config
from src.index.pipeline import assess_scenario
from src.index.planning import optimize_support
from src.network import (
    ScenarioConfig,
    build_modified_case39,
    compute_short_circuit,
    screen_pois,
    solve_powerflow,
)

router = APIRouter(prefix="/api")


def _req_to_cfg(req: AssessRequest) -> ScenarioConfig:
    return ScenarioConfig(
        ires_penetration_pct=req.ires_penetration_pct,
        load_scale=req.load_scale,
        line_impedance_scale=req.line_impedance_scale,
        ibr_output_scale=req.ibr_output_scale,
        ibr_rated_mva=req.ibr_rated_mva,
        tie_line_x_pu=req.tie_line_x_pu,
        tie_line_xr=req.tie_line_xr,
        scr_override=req.scr_override,
        control_mode=req.control_mode,
        pll_bw_hz=req.pll_bw_hz,
        current_loop_bw_hz=req.current_loop_bw_hz,
        delay_ms=req.delay_ms,
        gfm_virtual_inertia_s=req.gfm_virtual_inertia_s,
        gfm_virtual_damping_pu=req.gfm_virtual_damping_pu,
        gfm_virtual_x_pu=req.gfm_virtual_x_pu,
        hybrid_gfm_share=req.hybrid_gfm_share,
        syncon_mvar=req.syncon_mvar,
        syncon_xdpp_pu=req.syncon_xdpp_pu,
        syncon_h_s=req.syncon_h_s,
        syncon_d_pu=req.syncon_d_pu,
        syncon_avr_pss=req.syncon_avr_pss,
        study_poi_name=req.study_poi_name,
        disturbance_type=req.disturbance_type,
    )


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/defaults")
def get_defaults() -> dict[str, Any]:
    return {
        "norm_config": get_effective_norm_config(),
        "actions_config": load_actions_config(),
    }


@router.post("/assess", response_model=AssessResponse)
def api_assess(req: AssessRequest) -> AssessResponse:
    cfg = _req_to_cfg(req)
    custom_norm = None
    if req.custom_bounds:
        base_norm = get_effective_norm_config()
        merged_bounds = {**base_norm["bounds"]}
        for k, v in req.custom_bounds.items():
            if k in merged_bounds and v.get("max", 1.0) > v.get("min", 0.0):
                merged_bounds[k] = {"min": float(v["min"]), "max": float(v["max"])}
        custom_norm = {**base_norm, "bounds": merged_bounds}

    out = assess_scenario(
        cfg,
        weight_scheme="fitted" if req.weight_scheme == "custom" else req.weight_scheme,
        custom_weights=req.custom_weights if req.weight_scheme == "custom" else None,
        custom_norm_cfg=custom_norm,
        include_time_domain=req.include_time_domain,
    )

    p = out.meta.study_poi_bus_idx
    eigs_payload = [
        {
            "sigma": m.sigma,
            "omega": m.omega_rad_s,
            "freq_hz": m.freq_hz,
            "damping_ratio": m.damping_ratio,
            "dominant_states": m.dominant_states,
            "mode_label": m.mode_label,
        }
        for m in out.ss.modes
    ]

    imp_payload = {
        "freqs_hz": out.impedance.freqs_hz.tolist(),
        "bode_mag_db": out.impedance.bode_mag_db.tolist(),
        "bode_phase_deg": out.impedance.bode_phase_deg.tolist(),
        "nyquist_real": out.impedance.nyquist_real.tolist(),
        "nyquist_imag": out.impedance.nyquist_imag.tolist(),
        "sigma_min_vals": out.impedance.sigma_min_vals.tolist(),
        "eta_imp": out.impedance.eta_imp,
        "nyquist_encirclements": out.impedance.nyquist_encirclements,
        "nyquist_passed": out.impedance.nyquist_passed,
    }

    td_payload = None
    if out.time_domain is not None:
        td = out.time_domain
        td_payload = {
            "t_s": td.t_s.tolist(),
            "v_pu": td.v_pu.tolist(),
            "freq_hz": td.freq_hz.tolist(),
            "delta_pll_deg": td.delta_pll_deg.tolist(),
            "i_conv_pu": td.i_conv_pu.tolist(),
            "max_v_dev_pu": td.max_v_dev_pu,
            "settling_time_s": td.settling_time_s,
            "obs_damping": td.obs_damping,
            "max_freq_dev_hz": td.max_freq_dev_hz,
            "diverged": td.diverged,
        }

    return AssessResponse(
        operating_point={
            "poi_name": out.meta.study_poi_name,
            "v_pu": out.raw_inputs.v_pu,
            "p_ibr_mw": float(out.meta.ibr_bus_p_mw.get(p, 0.0)),
            "q_ibr_mvar": float(out.meta.ibr_bus_q_mvar.get(p, 0.0)),
            "q_sc_mvar": float(out.meta.syncon_q_mvar),
            "rho_local": out.raw_inputs.rho_local,
            "pf_converged": out.pf.converged,
        },
        raw_metrics={
            "afl_gva": out.raw_inputs.afl_gva,
            "scr": out.raw_inputs.scr,
            "scr_eff": out.raw_inputs.scr,
            "scr_eff_additive": float(out.sc.scr_eff_additive[p]),
            "wscr": out.raw_inputs.wscr,
            "v_pu": out.raw_inputs.v_pu,
            "vsf": out.raw_inputs.vsf,
            "vlr": out.raw_inputs.vlr,
            "zeta_min": out.raw_inputs.zeta_min,
            "h2_norm": out.raw_inputs.h2_norm if out.h2.is_finite else None,
            "h2_is_finite": out.h2.is_finite,
            "eta_imp": out.raw_inputs.eta_imp,
            "delta_scr": out.raw_inputs.delta_scr,
            "delta_zeta": out.raw_inputs.delta_zeta,
            "delta_eta": out.raw_inputs.delta_eta,
            "delta_qsc_pu": out.raw_inputs.delta_qsc_pu,
        },
        layers=out.layers.as_dict(),
        asc_dgsi=out.asc_dgsi,
        asc_dgsi_equal=out.asc_dgsi_equal,
        asc_dgsi_entropy=out.asc_dgsi_entropy,
        class_name=out.class_name,
        risk_level=out.action.risk_level,
        security_gates={
            "voltage_ok": out.security_gates.voltage_ok,
            "current_ok": out.security_gates.current_ok,
            "eigenvalue_ok": out.security_gates.eigenvalue_ok,
            "nyquist_ok": out.security_gates.nyquist_ok,
            "scr_ok": out.security_gates.scr_ok,
            "delay_ok": out.security_gates.delay_ok,
            "all_passed": out.security_gates.all_passed,
            "failed_checks": out.security_gates.failed_checks,
        },
        weakest_layer=out.action.weakest_layer,
        recommended_action=out.action.recommended_action,
        class_action=out.action.class_action,
        what_if_patch=out.action.what_if_patch,
        weights_used=out.weights_used,
        eigenvalues=eigs_payload,
        impedance=imp_payload,
        time_domain=td_payload,
        runtime_s=out.runtime_s,
    )


@router.post("/screen")
def api_screen(req: ScreenRequest) -> dict[str, Any]:
    cfg = ScenarioConfig(
        ires_penetration_pct=req.ires_penetration_pct,
        load_scale=req.load_scale,
        line_impedance_scale=req.line_impedance_scale,
        control_mode=req.control_mode,
        syncon_mvar=req.syncon_mvar,
    )
    net, meta = build_modified_case39(cfg)
    pf = solve_powerflow(net, meta)
    sc = compute_short_circuit(pf, meta)
    scr_res = screen_pois(sc, meta)

    pois_out = []
    for item in scr_res.pois:
        pois_out.append(
            {
                "poi_name": item.poi_name,
                "bus_idx": item.bus_idx,
                "bus_num": item.bus_idx + 1,
                "afl_gva": item.afl_mva / 1000.0,
                "scr": item.scr,
                "wscr": item.wscr,
                "z_th_pu": item.z_th_pu,
                "v_pu": float(pf.v_pu[item.bus_idx]),
                "gamma_p": item.gamma_p,
                "is_weak": item.is_weak,
            }
        )

    # Return 40-bus network graph topology + voltages for interactive one-line view
    buses = [
        {
            "id": i,
            "name": str(net.bus.at[i, "name"]),
            "v_pu": float(pf.v_pu[i]),
            "is_poi": i in meta.candidate_poi_indices.values(),
            "is_study_poi": i == meta.study_poi_bus_idx,
            "is_sg_online": i in meta.online_sg_bus_indices,
        }
        for i in range(len(net.bus))
    ]
    branches = [
        {"from": int(r["from_bus"]), "to": int(r["to_bus"]), "kind": "line"}
        for _, r in net.line.iterrows()
        if bool(r["in_service"])
    ] + [
        {"from": int(r["hv_bus"]), "to": int(r["lv_bus"]), "kind": "trafo"}
        for _, r in net.trafo.iterrows()
        if bool(r["in_service"])
    ]

    return {
        "pois": pois_out,
        "weak_poi_names": scr_res.weak_poi_names,
        "buses": buses,
        "branches": branches,
    }


@router.post("/plan")
def api_plan(req: PlanRequest) -> dict[str, Any]:
    base_cfg = _req_to_cfg(req.base)

    def _assess_fn(c: ScenarioConfig) -> dict[str, Any]:
        out = assess_scenario(c, include_time_domain=False)
        return {
            "asc_dgsi": out.asc_dgsi,
            "class_name": out.class_name,
            "scr_eff": out.raw_inputs.scr,
            "zeta_min": out.raw_inputs.zeta_min,
            "eta_imp": out.raw_inputs.eta_imp,
        }

    plan = optimize_support(base_cfg, _assess_fn, lambda_c=req.lambda_c)
    return {
        "baseline": plan.baseline.__dict__,
        "recommended": plan.recommended.__dict__,
        "candidates": [c.__dict__ for c in plan.candidates],
    }


@router.get("/results/{table_id}")
def api_results(table_id: str) -> dict[str, Any]:
    tables_path = ROOT_DIR / "reports" / "tables" / "computed_tables.json"
    if not tables_path.exists():
        data = build_all_tables(save=True)
    else:
        data = json.loads(tables_path.read_text(encoding="utf-8"))

    if table_id == "all":
        report_path = ROOT_DIR / "reports" / "reproduction_report.md"
        fig_dir = ROOT_DIR / "reports" / "figures"
        figs = sorted([f.name for f in fig_dir.glob("*.png")]) if fig_dir.exists() else []
        return {
            **data,
            "paper_targets": load_paper_targets(),
            "figures": figs,
            "report_md": report_path.read_text(encoding="utf-8") if report_path.exists() else "",
        }

    if table_id not in data:
        raise HTTPException(status_code=404, detail=f"Unknown table_id '{table_id}'")
    return {"table_id": table_id, "data": data[table_id], "meta": data.get("meta", {})}


@router.get("/figures/{filename}")
def api_figure(filename: str) -> FileResponse:
    fig_path = (ROOT_DIR / "reports" / "figures" / filename).resolve()
    fig_dir = (ROOT_DIR / "reports" / "figures").resolve()
    if not str(fig_path).startswith(str(fig_dir)) or not fig_path.exists():
        raise HTTPException(status_code=404, detail="Figure not found")
    return FileResponse(fig_path)
