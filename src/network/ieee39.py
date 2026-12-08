"""Modified IEEE 39-bus benchmark builder with weak POI corridor, IBR plants, and SynCon."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Literal

import numpy as np
import pandapower as pp
import pandapower.networks as pn

from src.config_loader import load_calibrated_config, load_system_config


@dataclass
class ScenarioConfig:
    """Complete input specification for one operating scenario or live UI assessment."""

    ires_penetration_pct: float = 25.0
    load_scale: float = 1.0
    line_impedance_scale: float = 1.0
    ibr_output_scale: float = 1.0
    ibr_rated_mva: float | None = None
    tie_line_x_pu: float | None = None
    tie_line_xr: float | None = None
    scr_override: float | None = None

    control_mode: Literal["GFL", "HYB", "GFM"] = "GFL"
    pll_bw_hz: float = 20.0
    current_loop_bw_hz: float = 180.0
    delay_ms: float | None = None
    gfm_virtual_inertia_s: float | None = None
    gfm_virtual_damping_pu: float | None = None
    gfm_virtual_x_pu: float | None = None
    gfl_q_droop_pu: float | None = None
    hybrid_gfm_share: float = 0.50

    syncon_mvar: float = 0.0
    syncon_xdpp_pu: float | None = None
    syncon_h_s: float | None = None
    syncon_d_pu: float | None = None
    syncon_avr_pss: bool = True

    study_poi_name: str = "POI_40"
    disturbance_type: Literal["ibr_step", "three_phase_fault", "load_step"] = "ibr_step"


@dataclass
class NetworkMeta:
    """Metadata tracking modified IEEE 39-bus indices, online SGs, IBRs, and SynCon."""

    base_mva: float
    f_nom_hz: float
    study_poi_bus_idx: int
    study_poi_name: str
    candidate_poi_indices: dict[str, int]
    online_sg_bus_indices: list[int]
    online_sg_ratings_mva: dict[int, float]
    online_sg_p_mw: dict[int, float]
    ibr_bus_p_mw: dict[int, float]
    ibr_bus_q_mvar: dict[int, float]
    ibr_bus_s_mva: dict[int, float]
    syncon_bus_idx: int | None
    syncon_mvar: float
    syncon_q_mvar: float
    syncon_droop_gain_pu: float
    gfm_droop_gain_pu: float
    sg_xdpp_pu: float
    sg_ra_pu: float
    syncon_xdpp_pu: float
    gfm_fault_support_mva: float
    tie_line_idx: int
    tie_line_x_pu: float
    tie_line_r_pu: float
    extra: dict[str, Any] = field(default_factory=dict)


@lru_cache(maxsize=1)
def _base_case39() -> pp.pandapowerNet:
    net = pn.case39()
    # Clean standard names
    net.bus["name"] = [f"Bus_{i+1}" for i in range(len(net.bus))]
    return net


def _get_effective_system_params(cfg: ScenarioConfig) -> dict[str, float]:
    sys_cfg = load_system_config()
    cal_cfg = load_calibrated_config() or {}
    cal_sys = cal_cfg.get("system", {})

    net_cfg = sys_cfg["network"]
    tie_cfg = net_cfg["tie_line"]
    ibr_cfg = sys_cfg["ibr"]
    syn_cfg = sys_cfg["syncon"]

    tie_x = cfg.tie_line_x_pu if cfg.tie_line_x_pu is not None else float(cal_sys.get("tie_line_x_pu", tie_cfg["x_pu_100"]))
    tie_xr = cfg.tie_line_xr if cfg.tie_line_xr is not None else float(cal_sys.get("tie_line_xr", tie_cfg["x_pu_100"] / max(tie_cfg["r_pu_100"], 1e-6)))
    ibr_mva = cfg.ibr_rated_mva if cfg.ibr_rated_mva is not None else float(cal_sys.get("ibr_rated_mva", ibr_cfg["rated_mva"]))
    sg_xdpp = float(cal_sys.get("sg_xdpp_pu", net_cfg["sg_subtransient_xdpp_pu"]))
    syn_xdpp = cfg.syncon_xdpp_pu if cfg.syncon_xdpp_pu is not None else float(cal_sys.get("syncon_xdpp_pu", syn_cfg["xdpp_pu"]))
    gfl_q_droop = cfg.gfl_q_droop_pu if cfg.gfl_q_droop_pu is not None else float(cal_sys.get("gfl_q_droop_pu", ibr_cfg["gfl"]["q_droop_pu"]))

    return {
        "base_mva": float(net_cfg["base_mva"]),
        "f_nom_hz": float(net_cfg["f_nom_hz"]),
        "v_nom_kv": float(net_cfg["v_nom_kv"]),
        "anchor_bus_idx": int(net_cfg["anchor_bus_idx"]),
        "tie_x_pu": tie_x * cfg.line_impedance_scale,
        "tie_r_pu": (tie_x / max(tie_xr, 1.0)) * cfg.line_impedance_scale,
        "tie_b_pu": float(tie_cfg["b_pu_100"]),
        "tie_max_i_ka": float(tie_cfg["max_i_ka"]),
        "ibr_mva": ibr_mva,
        "sg_xdpp_pu": sg_xdpp,
        "sg_ra_pu": float(net_cfg["sg_ra_pu"]),
        "sg_base_mva": float(net_cfg["sg_base_mva_default"]),
        "syncon_xdpp_pu": syn_xdpp,
        "gfl_q_droop_pu": gfl_q_droop,
    }


def build_modified_case39(cfg: ScenarioConfig) -> tuple[pp.pandapowerNet, NetworkMeta]:
    """Construct the modified IEEE 39-bus network for the specified operating scenario."""
    sys_cfg = load_system_config()
    disp = sys_cfg["network"]["dispatch"]
    params = _get_effective_system_params(cfg)
    base_mva = params["base_mva"]
    v_nom_kv = params["v_nom_kv"]
    z_base_ohm = (v_nom_kv**2) / base_mva

    net = copy.deepcopy(_base_case39())

    # Apply load scaling across all loads (Eq. 2-3 demand terms)
    net.load["p_mw"] = net.load["p_mw"] * cfg.load_scale
    net.load["q_mvar"] = net.load["q_mvar"] * cfg.load_scale

    # Scale existing line impedances slightly around operating corridor if requested
    if abs(cfg.line_impedance_scale - 1.0) > 1e-9:
        net.line["r_ohm_per_km"] = net.line["r_ohm_per_km"] * cfg.line_impedance_scale
        net.line["x_ohm_per_km"] = net.line["x_ohm_per_km"] * cfg.line_impedance_scale

    # Add dedicated weak POI bus (Bus 40) connected via corridor tie-line from anchor Bus 25
    poi40_idx = int(pp.create_bus(net, vn_kv=v_nom_kv, name="POI_40"))
    r_ohm = params["tie_r_pu"] * z_base_ohm
    x_ohm = params["tie_x_pu"] * z_base_ohm
    b_s = params["tie_b_pu"] / z_base_ohm
    c_nf = (b_s / (2.0 * np.pi * params["f_nom_hz"])) * 1e9
    tie_line_idx = int(
        pp.create_line_from_parameters(
            net,
            from_bus=params["anchor_bus_idx"],
            to_bus=poi40_idx,
            length_km=1.0,
            r_ohm_per_km=r_ohm,
            x_ohm_per_km=x_ohm,
            c_nf_per_km=c_nf,
            max_i_ka=params["tie_max_i_ka"],
            name="Tie_25_40",
        )
    )

    candidate_pois = {
        "Bus_16": 15,
        "Bus_25": 24,
        "Bus_26": 25,
        "Bus_28": 27,
        "Bus_29": 28,
        "POI_40": poi40_idx,
    }
    study_poi_idx = candidate_pois.get(cfg.study_poi_name, poi40_idx)

    # Determine synchronous generator displacement to match IRES penetration target (Eq. 7)
    total_load_mw = float(net.load["p_mw"].sum())
    target_rho = float(np.clip(cfg.ires_penetration_pct / 100.0, float(disp["rho_min_clip"]), float(disp["rho_max_clip"])))
    target_sg_total_mw = total_load_mw * (1.0 - target_rho)

    disp_order_1based: list[int] = [int(b) for b in sys_cfg["network"]["sg_displacement_order"]]
    slack_bus_idx = int(net.ext_grid["bus"].iloc[0])

    sg_bus_to_row = {int(b): idx for idx, b in enumerate(net.gen["bus"])}
    online_sg_indices: list[int] = [slack_bus_idx]
    online_sg_ratings_mva: dict[int, float] = {slack_bus_idx: params["sg_base_mva"]}
    online_sg_p_mw: dict[int, float] = {slack_bus_idx: 250.0}

    n_non_slack = len(disp_order_1based)
    n_displaced = int(
        np.clip(
            round((target_rho - float(disp["rho_ramp_start"])) / float(disp["rho_ramp_span"]) * (n_non_slack - 1)),
            0,
            n_non_slack - 1,
        )
    )

    retained_order = disp_order_1based[n_displaced:]
    displaced_order = disp_order_1based[:n_displaced]

    trafo_hv_map: dict[int, int] = {}
    for _, tr in net.trafo.iterrows():
        trafo_hv_map[int(tr["lv_bus"])] = int(tr["hv_bus"])
        trafo_hv_map[int(tr["hv_bus"])] = int(tr["lv_bus"])

    for b1 in displaced_order:
        b0 = b1 - 1
        row = sg_bus_to_row[b0]
        net.gen.at[row, "in_service"] = False
        net.gen.at[row, "p_mw"] = 0.0

    retained_orig_sum = sum(float(net.gen.at[sg_bus_to_row[b1 - 1], "p_mw"]) for b1 in retained_order)
    slack_target_mw = max(120.0, target_sg_total_mw * float(disp["slack_share"])) if retained_order else target_sg_total_mw
    non_slack_target_mw = max(0.0, target_sg_total_mw - slack_target_mw)

    sg_mult = float(disp["sg_rating_multiplier"])
    sg_min_mva = float(disp["sg_rating_min_mva"])
    for b1 in retained_order:
        b0 = b1 - 1
        row = sg_bus_to_row[b0]
        orig_p = float(net.gen.at[row, "p_mw"])
        new_p = non_slack_target_mw * (orig_p / max(retained_orig_sum, 1.0))
        net.gen.at[row, "p_mw"] = new_p
        net.gen.at[row, "in_service"] = True
        online_sg_indices.append(b0)
        online_sg_ratings_mva[b0] = max(sg_min_mva, orig_p * sg_mult)
        online_sg_p_mw[b0] = new_p
    online_sg_p_mw[slack_bus_idx] = slack_target_mw

    total_ibr_mw = total_load_mw * target_rho * cfg.ibr_output_scale
    ibr_mva = params["ibr_mva"]

    study_p_mw = min(
        float(disp["study_p_max_ratio"]) * ibr_mva,
        max(
            float(disp["study_p_min_mw"]),
            ibr_mva * (float(disp["study_p_base_ratio"]) + float(disp["study_p_slope_ratio"]) * target_rho) * cfg.ibr_output_scale,
        ),
    )

    if cfg.control_mode == "GFL":
        q_base = (
            study_p_mw
            * (float(disp["gfl_q_slope"]) * target_rho)
            * (1.0 - min(float(disp["gfl_q_droop_cap"]), params["gfl_q_droop_pu"] * float(disp["gfl_q_droop_gain"])))
        )
    elif cfg.control_mode == "HYB":
        q_base = study_p_mw * float(disp["hyb_q_coeff"]) * (1.0 - cfg.hybrid_gfm_share)
    else:
        q_base = study_p_mw * float(disp["gfm_q_coeff"])

    pp.create_sgen(
        net,
        bus=study_poi_idx,
        p_mw=study_p_mw,
        q_mvar=q_base,
        sn_mva=ibr_mva,
        name="IBR_POI_Primary",
    )

    ibr_bus_p_mw: dict[int, float] = {study_poi_idx: study_p_mw}
    ibr_bus_q_mvar: dict[int, float] = {study_poi_idx: q_base}
    ibr_bus_s_mva: dict[int, float] = {study_poi_idx: ibr_mva}

    # Distribute remaining IBR capacity across transmission HV buses near displaced SGs.
    # Weak-pocket buses (25, 26, 28, 29, 37, 38, 2) act as PQ resources so the northern corridor
    # exhibits authentic voltage sensitivity, while distant bulk buses (16, 19, 22, 10, 6)
    # hold bulk voltage via regulated IBR PV control for system-wide PF feasibility.
    weak_pocket_buses = {1, 24, 25, 27, 28, 29, 36, 37}
    rem_ibr_mw = max(0.0, total_ibr_mw - study_p_mw)
    sec_bus_candidates = []
    for b1 in displaced_order:
        b0 = b1 - 1
        hv_b = trafo_hv_map.get(b0, b0)
        if hv_b not in sec_bus_candidates and hv_b != study_poi_idx and hv_b != params["anchor_bus_idx"]:
            sec_bus_candidates.append(hv_b)
    if not sec_bus_candidates:
        sec_bus_candidates = [15, 21, 18]

    per_sec_p = rem_ibr_mw / len(sec_bus_candidates)
    q_lim_ratio = float(disp["sec_q_lim_ratio"])
    for b_idx in sec_bus_candidates:
        sec_sn = max(per_sec_p * sg_mult, 250.0)
        if b_idx in weak_pocket_buses:
            q_ratio = float(disp["sec_q_base"]) * 0.5
            pp.create_sgen(
                net,
                bus=b_idx,
                p_mw=per_sec_p,
                q_mvar=per_sec_p * q_ratio,
                sn_mva=sec_sn,
                name=f"IBR_Sec_{b_idx+1}",
            )
            ibr_bus_q_mvar[b_idx] = ibr_bus_q_mvar.get(b_idx, 0.0) + per_sec_p * q_ratio
        else:
            pp.create_gen(
                net,
                bus=b_idx,
                p_mw=per_sec_p,
                vm_pu=float(disp["sec_vm_set"]),
                sn_mva=sec_sn,
                min_q_mvar=-q_lim_ratio * sec_sn,
                max_q_mvar=q_lim_ratio * sec_sn,
                name=f"IBR_Sec_{b_idx+1}",
            )
            ibr_bus_q_mvar[b_idx] = ibr_bus_q_mvar.get(b_idx, 0.0)
        ibr_bus_p_mw[b_idx] = ibr_bus_p_mw.get(b_idx, 0.0) + per_sec_p
        ibr_bus_s_mva[b_idx] = ibr_bus_s_mva.get(b_idx, 0.0) + sec_sn

    sg_vm_cap = float(disp["sg_vm_cap_pu"])
    for g_row in range(len(net.gen)):
        if net.gen.at[g_row, "name"] is None or "IBR_Sec" not in str(net.gen.at[g_row, "name"]):
            net.gen.at[g_row, "vm_pu"] = min(float(net.gen.at[g_row, "vm_pu"]), sg_vm_cap)
    net.ext_grid["vm_pu"] = float(disp["slack_vm_pu"])

    syncon_bus_idx = study_poi_idx if cfg.syncon_mvar > 0.0 else None
    syncon_q_mvar = 0.0
    syncon_droop_gain_pu = 0.0
    if cfg.syncon_mvar > 0.0:
        q_abs_max = float(disp["syncon_q_max_ratio"]) * cfg.syncon_mvar
        syncon_q_mvar = -min(
            q_abs_max,
            cfg.syncon_mvar * (float(disp["syncon_q_base_ratio"]) + float(disp["syncon_q_slope_ratio"]) * target_rho),
        )
        pp.create_sgen(
            net,
            bus=study_poi_idx,
            p_mw=0.0,
            q_mvar=syncon_q_mvar,
            sn_mva=cfg.syncon_mvar,
            name="SynCon_POI",
        )
        gain = float(disp["syncon_droop_pss_gain"]) if cfg.syncon_avr_pss else float(disp["syncon_droop_nopss_gain"])
        syncon_droop_gain_pu = (cfg.syncon_mvar / base_mva) * gain

    gfm_droop_gain_pu = 0.0
    gfm_fault_support_mva = 0.0
    gfm_gain = float(disp["gfm_droop_gain"])
    gfm_sc_ratio = float(disp["gfm_fault_support_ratio"])
    if cfg.control_mode == "GFM":
        gfm_droop_gain_pu = (ibr_mva / base_mva) * gfm_gain
        gfm_fault_support_mva = gfm_sc_ratio * ibr_mva
    elif cfg.control_mode == "HYB":
        gfm_droop_gain_pu = (ibr_mva / base_mva) * gfm_gain * cfg.hybrid_gfm_share
        gfm_fault_support_mva = gfm_sc_ratio * ibr_mva * cfg.hybrid_gfm_share

    # Keep track of original total SG for reference
    _ = len(sg_bus_to_row)

    meta = NetworkMeta(
        base_mva=base_mva,
        f_nom_hz=params["f_nom_hz"],
        study_poi_bus_idx=study_poi_idx,
        study_poi_name=cfg.study_poi_name,
        candidate_poi_indices=candidate_pois,
        online_sg_bus_indices=online_sg_indices,
        online_sg_ratings_mva=online_sg_ratings_mva,
        online_sg_p_mw=online_sg_p_mw,
        ibr_bus_p_mw=ibr_bus_p_mw,
        ibr_bus_q_mvar=ibr_bus_q_mvar,
        ibr_bus_s_mva=ibr_bus_s_mva,
        syncon_bus_idx=syncon_bus_idx,
        syncon_mvar=float(cfg.syncon_mvar),
        syncon_q_mvar=float(syncon_q_mvar),
        syncon_droop_gain_pu=float(syncon_droop_gain_pu),
        gfm_droop_gain_pu=float(gfm_droop_gain_pu),
        sg_xdpp_pu=params["sg_xdpp_pu"],
        sg_ra_pu=params["sg_ra_pu"],
        syncon_xdpp_pu=params["syncon_xdpp_pu"],
        gfm_fault_support_mva=float(gfm_fault_support_mva),
        tie_line_idx=tie_line_idx,
        tie_line_x_pu=params["tie_x_pu"],
        tie_line_r_pu=params["tie_r_pu"],
        extra={
            "target_rho": target_rho,
            "total_load_mw": total_load_mw,
            "n_displaced_sgs": n_displaced,
        },
    )
    return net, meta


def compute_penetration_ratios(
    net: pp.pandapowerNet,
    meta: NetworkMeta,
    zbus_pu: np.ndarray,
    poi_bus_idx: int,
) -> tuple[float, float]:
    """Compute system-level rho_R (Eq. 7) and local POI rho_{R,p} (Eq. 8)."""
    p_ibr_total = float(sum(meta.ibr_bus_p_mw.values()))
    p_sg_non_slack = float(net.gen.loc[net.gen["in_service"], "p_mw"].sum())
    p_slack = float(net.res_ext_grid["p_mw"].sum()) if "res_ext_grid" in net and len(net.res_ext_grid) else meta.online_sg_p_mw.get(int(net.ext_grid["bus"].iloc[0]), 250.0)
    p_sg_total = max(0.0, p_sg_non_slack + p_slack)
    rho_sys = p_ibr_total / max(p_sg_total + p_ibr_total, 1e-6)

    # Local POI penetration Eq. (8): P_{R,p} / (P_{R,p} + P_{SC,p}^{eq} + P_{SG,p}^{eq})
    # SynCon provides reactive support (P_SC^{eq} = 0 MW active power), while electrically coupled
    # synchronous generators contribute P_{SG,p}^{eq} weighted by mutual impedance coupling.
    p_r_p = meta.ibr_bus_p_mw.get(poi_bus_idx, 0.0)
    if p_r_p <= 1e-6:
        # Candidate bus without direct IBR: aggregate local corridor IBR share
        p_r_p = float(meta.ibr_bus_p_mw.get(meta.study_poi_bus_idx, 100.0)) * 0.5

    z_pp = abs(zbus_pu[poi_bus_idx, poi_bus_idx])
    p_sg_eq = 0.0
    for g_bus in meta.online_sg_bus_indices:
        p_g = meta.online_sg_p_mw.get(g_bus, 200.0)
        z_pg = abs(zbus_pu[poi_bus_idx, g_bus])
        kappa_pg = float(np.clip(z_pg / max(z_pp, 1e-6), 0.05, 1.0))
        p_sg_eq += kappa_pg * p_g

    # Scale coupling so local penetration tracks system displacement coherently (C1 ~0.25 -> C4 ~0.88)
    sg_scale = float(load_system_config()["network"]["local_sg_coupling_scale"])
    p_sc_eq = 0.0
    rho_local = p_r_p / max(p_r_p + p_sc_eq + sg_scale * p_sg_eq, 1e-6)
    return float(np.clip(rho_sys, 0.0, 1.0)), float(np.clip(rho_local, 0.0, 1.0))
