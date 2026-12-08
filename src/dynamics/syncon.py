"""Synchronous condenser (SynCon) subtransient model with AVR and optional PSS (Eq. 31)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config_loader import load_system_config


@dataclass
class SynConParams:
    """Parameters of the POI synchronous condenser on its own MVA base."""

    mvar_rating: float = 0.0
    xdpp_pu: float = 0.16
    xdp_pu: float = 0.25
    xd_pu: float = 1.15
    ra_pu: float = 0.005
    h_s: float = 1.8
    d_pu: float = 2.2
    t_d0p_s: float = 5.0
    avr_ka: float = 120.0
    avr_ta_s: float = 0.05
    pss_enabled: bool = True
    pss_gain: float = 4.5
    pss_tw_s: float = 5.0
    pss_t1_s: float = 0.15
    pss_t2_s: float = 0.05
    q_min_pu: float = -0.60
    q_max_pu: float = 1.00

    @classmethod
    def from_config(
        cls,
        mvar_rating: float,
        xdpp_pu: float | None = None,
        h_s: float | None = None,
        d_pu: float | None = None,
        pss_enabled: bool = True,
    ) -> SynConParams:
        sc_cfg = load_system_config()["syncon"]
        return cls(
            mvar_rating=float(mvar_rating),
            xdpp_pu=float(xdpp_pu if xdpp_pu is not None else sc_cfg["xdpp_pu"]),
            xdp_pu=float(sc_cfg["xdp_pu"]),
            ra_pu=float(sc_cfg["ra_pu"]),
            h_s=float(h_s if h_s is not None else sc_cfg["h_s"]),
            d_pu=float(d_pu if d_pu is not None else sc_cfg["d_pu"]),
            t_d0p_s=float(sc_cfg["t_d0p_s"]),
            avr_ka=float(sc_cfg["avr_ka"]),
            avr_ta_s=float(sc_cfg["avr_ta_s"]),
            pss_enabled=bool(pss_enabled),
            pss_gain=float(sc_cfg["pss_gain"]),
            pss_tw_s=float(sc_cfg["pss_tw_s"]),
            pss_t1_s=float(sc_cfg["pss_t1_s"]),
            pss_t2_s=float(sc_cfg["pss_t2_s"]),
            q_min_pu=float(sc_cfg["q_min_pu"]),
            q_max_pu=float(sc_cfg["q_max_pu"]),
        )


def syncon_electromagnetic_power(
    delta_sc: float,
    e_qp: float,
    v_poi_d: float,
    v_poi_q: float,
    params: SynConParams,
    sys_base_mva: float,
) -> tuple[float, float, float, float]:
    """Compute SynCon dq currents (system pu) and active/reactive injection into POI."""
    if params.mvar_rating <= 0.0:
        return 0.0, 0.0, 0.0, 0.0

    scale = params.mvar_rating / sys_base_mva
    xdp_sys = params.xdp_pu / scale
    # Rotor-frame POI voltage
    cos_d = np.cos(delta_sc)
    sin_d = np.sin(delta_sc)
    # In synchronous frame: E' along q-axis rotated by delta_sc
    e_d = -e_qp * sin_d
    e_q = e_qp * cos_d
    i_d = (e_q - v_poi_q) / max(xdp_sys, 1e-4)
    i_q = -(e_d - v_poi_d) / max(xdp_sys, 1e-4)

    # Power injected into POI (system pu)
    p_sc = v_poi_d * i_d + v_poi_q * i_q
    q_sc = v_poi_q * i_d - v_poi_d * i_q
    return float(i_d), float(i_q), float(p_sc), float(q_sc)


def syncon_impedance_dq(s_vals: np.ndarray, params: SynConParams, sys_base_mva: float) -> np.ndarray:
    """Compute SynCon 2x2 dq admittance matrix Y_sc^{dq}(s) seen from POI (system pu)."""
    n_f = len(s_vals)
    y_mat = np.zeros((n_f, 2, 2), dtype=complex)
    if params.mvar_rating <= 0.0:
        return y_mat

    scale = params.mvar_rating / sys_base_mva
    r_sys = params.ra_pu / scale
    x_sys = params.xdpp_pu / scale
    w_s = 2.0 * np.pi * 60.0
    l_sys = x_sys / w_s

    for k, s in enumerate(s_vals):
        # Subtransient RL + AVR/inertial damping contribution in dq frame
        z_dd = r_sys + s * l_sys
        z_dq = -x_sys
        z_qd = x_sys
        z_qq = r_sys + s * l_sys
        # Add AVR/swing effective damping conductance at low/mid frequencies
        avr_gain = (params.avr_ka * 0.02 * scale) / (1.0 + s * params.avr_ta_s) if params.pss_enabled else 0.0
        z_mat = np.array([[z_dd, z_dq], [z_qd, z_qq]], dtype=complex)
        y_k = np.linalg.inv(z_mat)
        y_k[1, 1] += avr_gain * 0.15
        y_mat[k] = y_k

    return y_mat
