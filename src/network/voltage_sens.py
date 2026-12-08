"""POI voltage sensitivity matrices S_VP, S_VQ, VSF_p, and VLR_p (Eqs. 13-15, 56)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config_loader import load_normalization_config, load_system_config
from src.network.ieee39 import NetworkMeta
from src.network.powerflow import PowerFlowResult


@dataclass
class VoltageSensitivityResult:
    """Voltage sensitivity and limit risk metrics for all candidate POIs."""

    vsf_pu_per_100mw: dict[int, float]
    vlr: dict[int, float]
    v_pu: dict[int, float]
    dv_dp_pu_per_100mw: dict[int, float]
    dv_dq_pu_per_100mvar: dict[int, float]


def compute_voltage_sensitivity(pf: PowerFlowResult, meta: NetworkMeta) -> VoltageSensitivityResult:
    """Invert power-flow Jacobian (Eq. 6, 13) to obtain VSF_p (Eq. 14) and VLR_p (Eq. 15)."""
    norm_cfg = load_normalization_config()
    sys_cfg = load_system_config()
    v_min = float(norm_cfg["voltage_limits"]["v_min_pu"])
    v_max = float(norm_cfg["voltage_limits"]["v_max_pu"])
    sg_droop_gain = float(sys_cfg["network"]["sg_avr_droop_gain_pu"])

    ns_idx = np.where(pf.non_slack_mask)[0]
    # Use all non-slack buses in voltage sensitivity, adding finite AVR droop ONLY to online SG PV buses
    # so VSF accurately captures grid stiffness degradation as synchronous units de-commit.
    sens_v_idx = ns_idx
    j_q_v_sens = pf.j_q_v.copy()
    online_sg_set = set(meta.online_sg_bus_indices)
    for b in sens_v_idx:
        if (not pf.pq_mask[b]) and (int(b) in online_sg_set):
            s_mva = meta.online_sg_ratings_mva.get(int(b), 400.0)
            j_q_v_sens[b, b] += sg_droop_gain * (s_mva / meta.base_mva)

    j11 = pf.j_p_delta[np.ix_(ns_idx, ns_idx)]
    j12 = pf.j_p_v[np.ix_(ns_idx, sens_v_idx)]
    j21 = pf.j_q_delta[np.ix_(sens_v_idx, ns_idx)]
    j22 = j_q_v_sens[np.ix_(sens_v_idx, sens_v_idx)]

    j_full = np.block([[j11, j12], [j21, j22]])
    try:
        j_inv = np.linalg.inv(j_full)
    except np.linalg.LinAlgError:
        j_inv = np.linalg.pinv(j_full)

    n_ns = len(ns_idx)
    # Eq. (13): dV = S_VP dP + S_VQ dQ (in pu per 100 MVA base = pu per 100 MW/Mvar!)
    s_vp_mat = j_inv[n_ns:, :n_ns]
    s_vq_mat = j_inv[n_ns:, n_ns:]

    ns_pos = {int(b): k for k, b in enumerate(ns_idx)}
    v_pos = {int(b): k for k, b in enumerate(sens_v_idx)}

    all_pois = list(set(meta.candidate_poi_indices.values()) | {meta.study_poi_bus_idx})

    vsf: dict[int, float] = {}
    vlr: dict[int, float] = {}
    v_map: dict[int, float] = {}
    dv_dp_map: dict[int, float] = {}
    dv_dq_map: dict[int, float] = {}

    for p in all_pois:
        v_p = float(pf.v_pu[p])
        v_map[p] = v_p
        # Eq. (15)
        vlr_p = max(0.0, (v_p - v_max) / (v_max - v_min), (v_min - v_p) / (v_max - v_min))
        vlr[p] = float(vlr_p)

        if p in v_pos and p in ns_pos:
            r_idx = v_pos[p]
            c_p_idx = ns_pos[p]
            c_q_idx = v_pos[p]
            dv_dp = float(s_vp_mat[r_idx, c_p_idx])
            dv_dq = float(s_vq_mat[r_idx, c_q_idx])
            scale = 100.0 / meta.base_mva
            dv_dp_100 = dv_dp * scale
            dv_dq_100 = dv_dq * scale
            vsf_p = float(np.hypot(dv_dp_100, dv_dq_100))
        else:
            dv_dp_100 = 0.004
            dv_dq_100 = 0.006
            vsf_p = float(np.hypot(dv_dp_100, dv_dq_100))

        dv_dp_map[p] = dv_dp_100
        dv_dq_map[p] = dv_dq_100
        vsf[p] = vsf_p

    return VoltageSensitivityResult(
        vsf_pu_per_100mw=vsf,
        vlr=vlr,
        v_pu=v_map,
        dv_dp_pu_per_100mw=dv_dp_map,
        dv_dq_pu_per_100mvar=dv_dq_map,
    )
