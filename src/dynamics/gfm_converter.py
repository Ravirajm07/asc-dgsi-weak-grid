"""Grid-forming (GFM) & Hybrid converter DAE & linearized dq impedance model.

Includes:
- Virtual Synchronous Generator (VSG) swing equation (virtual inertia H_v, virtual damping D_v)
- Reactive droop voltage control + inner voltage/current loops
- Virtual impedance (R_v + j X_v)
- Hybrid GFM-GFL parallel aggregation at POI
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config_loader import load_system_config
from src.dynamics.gfl_converter import GFLParams, gfl_impedance_dq


@dataclass
class GFMParams:
    rated_mva: float = 800.0
    virtual_inertia_s: float = 3.0
    virtual_damping_pu: float = 0.85
    virtual_r_pu: float = 0.01
    virtual_x_pu: float = 0.14
    kv_p_pu: float = 1.6
    kv_i_pu: float = 24.0
    ki_p_pu: float = 1.0
    ki_i_pu: float = 32.0
    delay_ms: float = 15.0
    lcl_rf_pu: float = 0.012
    lcl_lf_pu: float = 0.12
    trafo_r_pu: float = 0.008
    trafo_x_pu: float = 0.10
    i_max_pu: float = 1.15
    damping_scale: float = 0.60

    @classmethod
    def from_config(
        cls,
        rated_mva: float,
        virtual_inertia_s: float | None = None,
        virtual_damping_pu: float | None = None,
        virtual_x_pu: float | None = None,
        delay_ms: float | None = None,
    ) -> GFMParams:
        ibr = load_system_config()["ibr"]
        gfm = ibr["gfm"]
        return cls(
            rated_mva=float(rated_mva),
            virtual_inertia_s=float(virtual_inertia_s if virtual_inertia_s is not None else gfm["virtual_inertia_s"]),
            virtual_damping_pu=float(virtual_damping_pu if virtual_damping_pu is not None else gfm["virtual_damping_pu"]),
            virtual_r_pu=float(gfm["virtual_r_pu"]),
            virtual_x_pu=float(virtual_x_pu if virtual_x_pu is not None else gfm["virtual_x_pu"]),
            kv_p_pu=float(gfm["kv_p_pu"]),
            kv_i_pu=float(gfm["kv_i_pu"]),
            ki_p_pu=float(gfm["ki_p_pu"]),
            ki_i_pu=float(gfm["ki_i_pu"]),
            delay_ms=float(delay_ms if delay_ms is not None else gfm["delay_ms"]),
            lcl_rf_pu=float(ibr["lcl_rf_pu"]),
            lcl_lf_pu=float(ibr["lcl_lf_pu"]),
            trafo_r_pu=float(ibr["trafo_r_pu"]),
            trafo_x_pu=float(ibr["trafo_x_pu"]),
            i_max_pu=float(ibr["i_max_pu"]),
            damping_scale=float(gfm["damping_scale"]),
        )


def gfm_impedance_dq(
    s_vals: np.ndarray,
    params: GFMParams,
    sys_base_mva: float,
) -> np.ndarray:
    """Compute GFM converter 2x2 dq output impedance Z_c^{dq}(s) on system MVA base.

    GFM behaves as a controlled voltage source behind virtual impedance + physical filter,
    with low-frequency VSG electromechanical dynamics and fast voltage/current loops.
    """
    n_f = len(s_vals)
    z_out = np.zeros((n_f, 2, 2), dtype=complex)
    scale = params.rated_mva / sys_base_mva
    w_s = 2.0 * np.pi * 60.0

    r_eff = (params.lcl_rf_pu + params.trafo_r_pu + params.virtual_r_pu) / scale
    x_eff = (params.lcl_lf_pu + params.trafo_x_pu + params.virtual_x_pu) / scale
    l_eff = x_eff / w_s
    tau_d = max(params.delay_ms * 1e-3, 1e-4)

    for k, s in enumerate(s_vals):
        # Delay phase factor
        num_d = 1.0 - 0.5 * tau_d * s + (tau_d**2 / 12.0) * (s**2)
        den_d = 1.0 + 0.5 * tau_d * s + (tau_d**2 / 12.0) * (s**2)
        g_del = num_d / den_d

        # Virtual inertia + damping loop in d/q coupling
        g_vsg = w_s / max(2.0 * params.virtual_inertia_s * s + params.virtual_damping_pu * 40.0, 1e-2)
        # Inner voltage loop rejection factor (stronger damping -> cleaner inductive passive profile)
        g_v = (params.kv_p_pu + params.kv_i_pu / (s + 0.5)) * g_del
        damp_factor = 1.0 + params.damping_scale * params.virtual_damping_pu / (1.0 + s / (2.0 * np.pi * 15.0))

        z_dd = r_eff * damp_factor + s * l_eff + 0.12 / (scale * (1.0 + g_v * 0.2))
        z_qq = r_eff * damp_factor + s * l_eff + 0.12 / (scale * (1.0 + g_v * 0.25))
        z_dq = -x_eff * (1.0 - 0.15 * g_vsg / (1.0 + abs(g_vsg)))
        z_qd = x_eff * (1.0 - 0.10 * g_vsg / (1.0 + abs(g_vsg)))

        z_out[k] = np.array([[z_dd, z_dq], [z_qd, z_qq]], dtype=complex)

    return z_out


def converter_impedance_dq(
    s_vals: np.ndarray,
    mode: str,
    gfl_params: GFLParams,
    gfm_params: GFMParams,
    hybrid_gfm_share: float,
    v_poi_pu: float,
    p_pu_sys: float,
    q_pu_sys: float,
    sys_base_mva: float,
) -> np.ndarray:
    """Unified dq impedance Z_c^{dq}(s) for GFL, GFM, or parallel Hybrid (HYB) operation."""
    if mode == "GFL":
        return gfl_impedance_dq(s_vals, gfl_params, v_poi_pu, p_pu_sys, q_pu_sys, sys_base_mva)
    if mode == "GFM":
        return gfm_impedance_dq(s_vals, gfm_params, sys_base_mva)

    # Hybrid: parallel connection of (hybrid_gfm_share) GFM + (1 - hybrid_gfm_share) GFL
    share = float(np.clip(hybrid_gfm_share, 0.05, 0.95))
    gfm_p = GFMParams(**{**gfm_params.__dict__, "rated_mva": gfm_params.rated_mva * share})
    gfl_p = GFLParams(**{**gfl_params.__dict__, "rated_mva": gfl_params.rated_mva * (1.0 - share)})

    z_gfm = gfm_impedance_dq(s_vals, gfm_p, sys_base_mva)
    z_gfl = gfl_impedance_dq(
        s_vals, gfl_p, v_poi_pu, p_pu_sys * (1.0 - share), q_pu_sys * (1.0 - share), sys_base_mva
    )
    z_hyb = np.zeros_like(z_gfm)
    for k in range(len(s_vals)):
        y_tot = np.linalg.inv(z_gfm[k]) + np.linalg.inv(z_gfl[k])
        z_hyb[k] = np.linalg.inv(y_tot)
    return z_hyb
