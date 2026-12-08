"""AC power-flow solver, Ybus extraction, and analytical Jacobian blocks (Eqs. 1-6)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandapower as pp

from src.network.ieee39 import NetworkMeta


@dataclass
class PowerFlowResult:
    """Steady-state AC power-flow solution and analytical Jacobian."""

    converged: bool
    v_pu: np.ndarray
    delta_rad: np.ndarray
    p_net_pu: np.ndarray
    q_net_pu: np.ndarray
    y_bus: np.ndarray
    j_p_delta: np.ndarray
    j_p_v: np.ndarray
    j_q_delta: np.ndarray
    j_q_v: np.ndarray
    non_slack_mask: np.ndarray
    pq_mask: np.ndarray
    max_mismatch_pu: float


def compute_jacobian_blocks(
    v_pu: np.ndarray,
    delta_rad: np.ndarray,
    y_bus: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact P, Q injections (Eqs. 4-5) and analytical Jacobian blocks (Eq. 6)."""
    n = len(v_pu)
    g = y_bus.real
    b = y_bus.imag

    d_theta = delta_rad[:, None] - delta_rad[None, :]
    cos_t = np.cos(d_theta)
    sin_t = np.sin(d_theta)

    # Eqs. (4)-(5)
    g_cos_b_sin = g * cos_t + b * sin_t
    g_sin_b_cos = g * sin_t - b * cos_t

    p_calc = v_pu * (g_cos_b_sin @ v_pu)
    q_calc = v_pu * (g_sin_b_cos @ v_pu)

    vv = np.outer(v_pu, v_pu)
    j_p_delta = vv * (g * sin_t - b * cos_t)
    j_q_delta = -vv * (g * cos_t + b * sin_t)

    # Diagonal terms
    np.fill_diagonal(j_p_delta, -q_calc - (v_pu**2) * np.diag(b))
    np.fill_diagonal(j_q_delta, p_calc - (v_pu**2) * np.diag(g))

    j_p_v = v_pu[:, None] * g_cos_b_sin
    np.fill_diagonal(j_p_v, p_calc / np.maximum(v_pu, 1e-6) + v_pu * np.diag(g))

    j_q_v = v_pu[:, None] * g_sin_b_cos
    np.fill_diagonal(j_q_v, q_calc / np.maximum(v_pu, 1e-6) - v_pu * np.diag(b))

    return p_calc, q_calc, j_p_delta, j_p_v, j_q_delta, j_q_v


def solve_powerflow(net: pp.pandapowerNet, meta: NetworkMeta) -> PowerFlowResult:
    """Solve AC power flow via pandapower and build exact Ybus & Jacobian (Eqs. 1-6)."""
    try:
        pp.runpp(net, algorithm="nr", numba=True, calculate_voltage_angles=True, enforce_q_lims=False)
        converged = bool(net.converged)
    except Exception:
        converged = False

    n_bus = len(net.bus)
    if not converged:
        # Fallback flat-ish start with dc power flow initialization
        try:
            pp.runpp(net, algorithm="nr", init="dc", numba=True, max_iteration=40)
            converged = bool(net.converged)
        except Exception:
            converged = False

    if converged:
        v_pu = net.res_bus["vm_pu"].to_numpy(dtype=float)
        delta_rad = np.deg2rad(net.res_bus["va_degree"].to_numpy(dtype=float))
        p_net_pu = -net.res_bus["p_mw"].to_numpy(dtype=float) / meta.base_mva
        q_net_pu = -net.res_bus["q_mvar"].to_numpy(dtype=float) / meta.base_mva
    else:
        v_pu = np.ones(n_bus, dtype=float)
        delta_rad = np.zeros(n_bus, dtype=float)
        p_net_pu = np.zeros(n_bus, dtype=float)
        q_net_pu = np.zeros(n_bus, dtype=float)

    # Extract exact internal Ybus in system pu
    y_bus_sparse = net._ppc["internal"]["Ybus"]
    bus_lookup = net._pd2ppc_lookups["bus"]
    idx_map = bus_lookup[:n_bus]
    y_bus = y_bus_sparse[idx_map, :][:, idx_map].toarray().astype(complex)

    p_calc, q_calc, j_p_delta, j_p_v, j_q_delta, j_q_v = compute_jacobian_blocks(v_pu, delta_rad, y_bus)

    # Identify slack bus and PV generator buses
    slack_buses = set(int(b) for b in net.ext_grid["bus"].to_numpy())
    pv_buses = set(int(b) for b in net.gen.loc[net.gen["in_service"], "bus"].to_numpy()) | slack_buses

    non_slack_mask = np.array([i not in slack_buses for i in range(n_bus)], dtype=bool)
    pq_mask = np.array([i not in pv_buses for i in range(n_bus)], dtype=bool)

    # Include SynCon AVR and GFM voltage-droop stiffness in J_QV diagonal (dQ_support/dV)
    poi = meta.study_poi_bus_idx
    j_q_v_eff = j_q_v.copy()
    j_q_v_eff[poi, poi] += meta.syncon_droop_gain_pu + meta.gfm_droop_gain_pu

    mismatch = max(
        float(np.max(np.abs(p_calc[non_slack_mask] - p_net_pu[non_slack_mask]))) if converged else 1.0,
        float(np.max(np.abs(q_calc[pq_mask] - q_net_pu[pq_mask]))) if converged else 1.0,
    )

    return PowerFlowResult(
        converged=converged,
        v_pu=v_pu,
        delta_rad=delta_rad,
        p_net_pu=p_net_pu,
        q_net_pu=q_net_pu,
        y_bus=y_bus,
        j_p_delta=j_p_delta,
        j_p_v=j_p_v,
        j_q_delta=j_q_delta,
        j_q_v=j_q_v_eff,
        non_slack_mask=non_slack_mask,
        pq_mask=pq_mask,
        max_mismatch_pu=mismatch,
    )
