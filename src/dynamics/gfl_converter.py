"""Grid-following (GFL) converter DAE & linearized dq impedance model.

Includes:
- Synchronous Reference Frame PLL (SRF-PLL) with bandwidth f_pll (5-25 Hz)
- Inner dq current PI controllers + current saturation I_max
- Outer P/V_dc and Q/V droop controllers
- LCL filter + step-up transformer
- 2nd-order Pade approximation for cyber/control delay tau_d (10-150 ms)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config_loader import load_system_config


@dataclass
class GFLParams:
    rated_mva: float = 800.0
    pll_bw_hz: float = 20.0
    pll_zeta: float = 0.707
    current_loop_bw_hz: float = 180.0
    delay_ms: float = 40.0
    lcl_rf_pu: float = 0.012
    lcl_lf_pu: float = 0.12
    lcl_cf_pu: float = 0.045
    trafo_r_pu: float = 0.008
    trafo_x_pu: float = 0.10
    i_max_pu: float = 1.15
    dc_c_pu: float = 0.08
    kp_p_pu: float = 0.6
    ki_p_pu: float = 8.0
    kv_p_pu: float = 1.2
    kv_i_pu: float = 18.0
    q_droop_pu: float = 0.02

    outer_p_gain: float = 0.30
    outer_v_gain: float = 0.30
    cf_shunt_scale: float = 0.30

    @classmethod
    def from_config(
        cls,
        rated_mva: float,
        pll_bw_hz: float = 20.0,
        current_loop_bw_hz: float = 180.0,
        delay_ms: float | None = None,
        q_droop_pu: float | None = None,
    ) -> GFLParams:
        ibr = load_system_config()["ibr"]
        gfl = ibr["gfl"]
        return cls(
            rated_mva=float(rated_mva),
            pll_bw_hz=float(pll_bw_hz),
            pll_zeta=float(gfl["pll_zeta"]),
            current_loop_bw_hz=float(current_loop_bw_hz),
            delay_ms=float(delay_ms if delay_ms is not None else gfl["delay_ms"]),
            lcl_rf_pu=float(ibr["lcl_rf_pu"]),
            lcl_lf_pu=float(ibr["lcl_lf_pu"]),
            lcl_cf_pu=float(ibr["lcl_cf_pu"]),
            trafo_r_pu=float(ibr["trafo_r_pu"]),
            trafo_x_pu=float(ibr["trafo_x_pu"]),
            i_max_pu=float(ibr["i_max_pu"]),
            dc_c_pu=float(ibr["dc_c_pu"]),
            kp_p_pu=float(gfl["kp_p_pu"]),
            ki_p_pu=float(gfl["ki_p_pu"]),
            kv_p_pu=float(gfl["kv_p_pu"]),
            kv_i_pu=float(gfl["kv_i_pu"]),
            q_droop_pu=float(q_droop_pu if q_droop_pu is not None else gfl["q_droop_pu"]),
            outer_p_gain=float(gfl["outer_p_gain"]),
            outer_v_gain=float(gfl["outer_v_gain"]),
            cf_shunt_scale=float(gfl["cf_shunt_scale"]),
        )


def gfl_impedance_dq(
    s_vals: np.ndarray,
    params: GFLParams,
    v_poi_pu: float,
    p_pu_sys: float,
    q_pu_sys: float,
    sys_base_mva: float,
) -> np.ndarray:
    """Compute GFL converter 2x2 dq output impedance Z_c^{dq}(s) on system MVA base.

    Derived from small-signal coupling of LCL+transformer filter, inner current PI loop,
    SRF-PLL frame rotation, outer DC/Q loops, and 2nd-order Pade cyber/control delay.
    """
    n_f = len(s_vals)
    z_out = np.zeros((n_f, 2, 2), dtype=complex)
    scale = params.rated_mva / sys_base_mva
    w_s = 2.0 * np.pi * 60.0

    # Equivalent filter + transformer impedance on system pu base
    r_tot = (params.lcl_rf_pu + params.trafo_r_pu) / scale
    x_tot = (params.lcl_lf_pu + params.trafo_x_pu) / scale
    l_tot = x_tot / w_s

    # Current-loop PI gains tuned to current_loop_bw_hz
    w_ci = 2.0 * np.pi * params.current_loop_bw_hz
    kp_i = l_tot * w_ci
    ki_i = r_tot * w_ci + l_tot * (w_ci * 0.20) ** 2

    # PLL transfer function T_pll(s) = (kp_pll*s + ki_pll) / (s^2 + kp_pll*s + ki_pll)
    w_pll = 2.0 * np.pi * params.pll_bw_hz
    kp_pll = 2.0 * params.pll_zeta * w_pll / max(v_poi_pu, 0.5)
    ki_pll = (w_pll**2) / max(v_poi_pu, 0.5)

    tau_d = max(params.delay_ms * 1e-3, 1e-4)

    # Steady-state converter currents on system pu base
    i_d0 = p_pu_sys / max(v_poi_pu, 0.5)
    i_q0 = -q_pu_sys / max(v_poi_pu, 0.5)

    for k, s in enumerate(s_vals):
        # 2nd-order Pade delay approximation
        num_d = 1.0 - 0.5 * tau_d * s + (tau_d**2 / 12.0) * (s**2)
        den_d = 1.0 + 0.5 * tau_d * s + (tau_d**2 / 12.0) * (s**2)
        g_del = num_d / den_d

        # Passive filter + transformer dq matrix
        z_filt = np.array(
            [
                [r_tot + s * l_tot, -x_tot],
                [x_tot, r_tot + s * l_tot],
            ],
            dtype=complex,
        )

        # Inner current controller impedance contribution (delayed)
        g_ci = (kp_i + ki_i / (s + 1e-3)) * g_del
        z_ctrl = np.array(
            [
                [g_ci, 0.0],
                [0.0, g_ci],
            ],
            dtype=complex,
        )

        # PLL dynamics introduce asymmetric q->d/q negative-resistance-like admittance
        t_pll = (kp_pll * s + ki_pll) / (s**2 + kp_pll * v_poi_pu * s + ki_pll * v_poi_pu)
        y_pll = np.array(
            [
                [0.0, -i_q0 * t_pll * g_del],
                [0.0, i_d0 * t_pll * g_del],
            ],
            dtype=complex,
        )
        # Outer DC/P loop and Q/V droop admittance
        g_p = (params.kp_p_pu + params.ki_p_pu / (s + 0.1)) / max(params.dc_c_pu * s + 1.0, 0.2)
        g_v = (params.kv_p_pu + params.kv_i_pu / (s + 0.1)) * (0.25 + params.q_droop_pu)
        y_outer = np.array(
            [
                [-params.outer_p_gain * scale * g_p * g_del / (1.0 + s * 0.05), 0.0],
                [0.0, params.outer_v_gain * scale * g_v * g_del / (1.0 + s * 0.05)],
            ],
            dtype=complex,
        )

        # Total converter admittance Y_c = (Z_filt + Z_ctrl)^{-1} (I - Z_ctrl * Y_pll) + Y_outer
        y_inner = np.linalg.inv(z_filt + z_ctrl)
        y_tot = y_inner @ (np.eye(2, dtype=complex) - z_ctrl @ y_pll) + y_outer
        # Shunt filter capacitor C_f admittance in dq frame
        b_cf = params.lcl_cf_pu * scale
        c_cf = b_cf / w_s
        y_cf = np.array([[s * c_cf, -b_cf], [b_cf, s * c_cf]], dtype=complex)
        y_net = y_tot + y_cf * params.cf_shunt_scale

        z_out[k] = np.linalg.inv(y_net)

    return z_out
