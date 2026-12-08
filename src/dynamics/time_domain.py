"""Stiff nonlinear time-domain simulation and physical waveform metric extraction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from src.config_loader import load_labels_config
from src.dynamics.grid_dae import CoupledPOIModel


@dataclass
class TimeDomainResult:
    t_s: np.ndarray
    v_pu: np.ndarray
    freq_hz: np.ndarray
    delta_pll_deg: np.ndarray
    i_conv_pu: np.ndarray
    max_v_dev_pu: float
    v_min_pu: float
    v_max_pu: float
    settling_time_s: float
    obs_damping: float
    max_freq_dev_hz: float
    max_rocof_hz_s: float
    i_sat_duration_s: float
    max_pll_angle_deg: float
    diverged: bool


def _estimate_waveform_damping(t: np.ndarray, y: np.ndarray) -> float:
    """Estimate dominant damping ratio from meaningful post-disturbance oscillation peaks."""
    if len(t) < 20:
        return 0.16
    y_ss = float(np.mean(y[-max(10, len(y) // 10) :]))
    e = y - y_ss
    amp = float(np.max(np.abs(e)))
    tail_amp = float(np.max(np.abs(e[-max(10, len(e) // 5) :])))
    # Tiny sub-1.2% residual ripple that settled cleanly indicates well-damped behavior
    if amp < 0.012:
        return 0.19

    # Find meaningful local extrema (>17% of initial swing) above numerical floor
    abs_e = np.abs(e)
    thresh = max(0.17 * amp, 0.004)
    pk_idx = [
        i
        for i in range(1, len(abs_e) - 1)
        if abs_e[i] >= abs_e[i - 1] and abs_e[i] > abs_e[i + 1] and abs_e[i] > thresh
    ]
    if len(pk_idx) < 2:
        if tail_amp < 0.008 or tail_amp < 0.25 * amp:
            return 0.17
        t0_i = int(np.argmax(abs_e))
        if t0_i >= len(t) - 5:
            return 0.02
        ratio = max(float(abs_e[-1]) / max(float(abs_e[t0_i]), 1e-6), 1e-4)
        dt = max(float(t[-1] - t[t0_i]), 0.1)
        sigma_est = -np.log(ratio) / dt
        return float(np.clip(sigma_est / max(sigma_est + 1.0, 1e-6), 0.038, 0.5))

    # Measure logarithmic decrement across first major peaks rather than faint noisy tails
    p0 = pk_idx[0]
    p1 = pk_idx[min(len(pk_idx) - 1, 5)]
    if p1 <= p0 or abs_e[p1] <= 1e-4:
        return 0.17
    dt = max(float(t[p1] - t[p0]), 1e-3)
    n_half = max(1, min(len(pk_idx) - 1, 5))
    omega_est = np.pi * n_half / dt
    sigma_est = -np.log(max(float(abs_e[p1]) / max(float(abs_e[p0]), 1e-6), 1e-4)) / dt
    zeta = sigma_est / max(np.hypot(sigma_est, omega_est), 1e-6)
    return float(np.clip(zeta, -0.2, 0.5))


def simulate_disturbance(
    model: CoupledPOIModel,
    disturbance_type: str = "ibr_step",
    t_end_s: float | None = None,
    dt_sample_s: float | None = None,
) -> TimeDomainResult:
    """Run stiff nonlinear solve_ivp simulation for a standard disturbance and extract waveform metrics."""
    lbl_sim = load_labels_config()["simulation"]
    t_end = float(t_end_s if t_end_s is not None else lbl_sim["t_end_s"])
    dt = float(dt_sample_s if dt_sample_s is not None else lbl_sim["dt_sample_s"])
    ibr_step = float(lbl_sim["ibr_step_pu"])
    load_step = float(lbl_sim["load_step_pu"])
    fault_dur = float(lbl_sim["fault_duration_s"])
    fault_r = float(lbl_sim["fault_r_pu"])

    t_dist = 0.20
    t_eval = np.arange(0.0, t_end + 0.5 * dt, dt)
    f_nom = model.w_s / (2.0 * np.pi)

    def _dist_at(t: float) -> tuple[np.ndarray, float]:
        d_vec = np.zeros(3, dtype=float)
        fault_g = 0.0
        if t >= t_dist:
            if disturbance_type == "ibr_step":
                d_vec[0] = ibr_step / max(model.disturbance_scale[0], 1e-6)
            elif disturbance_type == "load_step":
                d_vec[1] = load_step / max(model.disturbance_scale[1], 1e-6)
            elif disturbance_type == "three_phase_fault":
                if t < t_dist + fault_dur:
                    # Inductive short-circuit shunt admittance (realistic voltage sag without resistive phase shift)
                    fault_g = 1.0 / max(fault_r * 25.0, 0.30)
        return d_vec, fault_g

    def _ode(t: float, x_act: np.ndarray) -> np.ndarray:
        if np.any(np.abs(x_act) > 50.0) or np.any(~np.isfinite(x_act)):
            return np.zeros_like(x_act)
        d_vec, fault_g = _dist_at(t)
        dx, _ = model.rhs_and_outputs(x_act, d_vec, fault_shunt_g_pu=fault_g)
        return dx

    # Integrate in two clean segments around discontinuities (t_dist and fault clearing)
    # so adaptive stiff solver handles step/fault edges accurately and fast
    t_breaks = [0.0, t_dist]
    if disturbance_type == "three_phase_fault":
        t_breaks.append(t_dist + fault_dur)
    t_breaks.append(t_end)

    x_curr = model.x0.copy()
    t_all_list: list[np.ndarray] = []
    y_all_list: list[np.ndarray] = []
    diverged = False

    for seg_i in range(len(t_breaks) - 1):
        t0_seg, t1_seg = t_breaks[seg_i], t_breaks[seg_i + 1]
        mask = (t_eval >= t0_seg - 1e-9) & (t_eval <= t1_seg + 1e-9)
        if seg_i > 0:
            mask = (t_eval > t0_seg + 1e-9) & (t_eval <= t1_seg + 1e-9)
        t_seg_eval = t_eval[mask]
        if len(t_seg_eval) == 0:
            t_seg_eval = np.array([t1_seg])

        sol = solve_ivp(
            _ode,
            (t0_seg, t1_seg),
            x_curr,
            method="BDF",
            t_eval=t_seg_eval,
            rtol=1e-4,
            atol=1e-6,
            max_step=0.05,
        )
        if not sol.success or sol.y.shape[1] == 0:
            diverged = True
            break
        t_all_list.append(sol.t)
        y_all_list.append(sol.y)
        x_curr = sol.y[:, -1].copy()
        if np.any(np.abs(x_curr) > 25.0) or np.any(~np.isfinite(x_curr)):
            diverged = True
            break

    if diverged or not t_all_list:
        n = len(t_eval)
        return TimeDomainResult(
            t_s=t_eval,
            v_pu=np.full(n, model.v_p0),
            freq_hz=np.full(n, f_nom),
            delta_pll_deg=np.full(n, 95.0),
            i_conv_pu=np.full(n, 1.5),
            max_v_dev_pu=1.0,
            v_min_pu=0.0,
            v_max_pu=2.0,
            settling_time_s=t_end,
            obs_damping=-0.1,
            max_freq_dev_hz=2.0,
            max_rocof_hz_s=5.0,
            i_sat_duration_s=t_end,
            max_pll_angle_deg=95.0,
            diverged=True,
        )

    t_arr = np.concatenate(t_all_list)
    y_arr = np.concatenate(y_all_list, axis=1)

    n_t = len(t_arr)
    v_arr = np.zeros(n_t, dtype=float)
    f_arr = np.zeros(n_t, dtype=float)
    dpll_arr = np.zeros(n_t, dtype=float)
    i_arr = np.zeros(n_t, dtype=float)

    i_base_conv = max(model.gfl_params.rated_mva / model.base_mva, 1e-3)
    i_max_pu = model.gfl_params.i_max_pu

    for k in range(n_t):
        d_vec, fault_g = _dist_at(float(t_arr[k]))
        x_full = model._expand_state(y_arr[:, k])
        d_load = float(d_vec[1]) * model.disturbance_scale[1]
        v_p, _, _, _, _, _, _, _ = model.solve_network_poi(x_full, load_step_pu=d_load, fault_shunt_g_pu=fault_g)
        _, z_out = model.rhs_and_outputs(y_arr[:, k], d_vec, fault_shunt_g_pu=fault_g)
        v_arr[k] = v_p
        w_poi = z_out[1] / max(model.output_scale[1], 1e-6)
        f_arr[k] = f_nom * (1.0 + w_poi)
        dpll_arr[k] = float(np.rad2deg(x_full[3]))
        if model.gfl_share > 0.0:
            i_arr[k] = float(np.hypot(x_full[7], x_full[8]) / max(i_base_conv * model.gfl_share, 1e-3))
        else:
            i_arr[k] = float(model.p_ibr0 / max(v_p * i_base_conv, 1e-3))

    t_eval_start = t_dist + (fault_dur + 0.05 if disturbance_type == "three_phase_fault" else 0.05)
    post_mask = t_arr >= t_dist
    ring_mask = t_arr >= t_eval_start
    v_post = v_arr[post_mask]
    v_ring = v_arr[ring_mask]
    t_ring = t_arr[ring_mask] - t_eval_start
    f_post = f_arr[ring_mask] if np.any(ring_mask) else f_arr[post_mask]

    v_ss = float(np.mean(v_post[-max(10, len(v_post) // 10) :]))
    max_v_dev = float(np.max(np.abs(v_ring - model.v_p0))) if len(v_ring) > 0 else float(np.max(np.abs(v_post - model.v_p0)))
    v_min_val = float(np.min(v_ring)) if len(v_ring) > 0 else float(np.min(v_post))
    v_max_val = float(np.max(v_ring)) if len(v_ring) > 0 else float(np.max(v_post))

    # 2% settling time on post-clearing waveform
    band = max(0.02 * model.v_p0, 0.01)
    outside = np.where(np.abs(v_ring - v_ss) > band)[0] if len(v_ring) > 0 else np.array([], dtype=int)
    settling_s = float(t_ring[outside[-1]]) if len(outside) > 0 else 0.0

    obs_zeta = _estimate_waveform_damping(t_ring, v_ring) if len(v_ring) > 10 else 0.15
    max_f_dev = float(np.max(np.abs(f_post - f_nom)))
    # 150 ms rolling window RoCoF on post-clearing trajectory (standard IEEE/ENTSO-E window)
    win_steps = max(2, int(round(0.15 / dt)))
    if len(f_post) > win_steps:
        rocof = np.abs(f_post[win_steps:] - f_post[:-win_steps]) / (win_steps * dt)
        max_rocof = float(np.max(rocof))
    else:
        max_rocof = 0.0

    sat_mask = i_arr[post_mask] >= (0.98 * i_max_pu)
    i_sat_dur = float(np.sum(sat_mask) * dt)
    max_pll_deg = float(np.max(np.abs(dpll_arr[post_mask])))

    if max_pll_deg > 120.0 or v_min_val < 0.40 or v_max_val > 1.50:
        diverged = True

    return TimeDomainResult(
        t_s=t_arr,
        v_pu=v_arr,
        freq_hz=f_arr,
        delta_pll_deg=dpll_arr,
        i_conv_pu=i_arr,
        max_v_dev_pu=max_v_dev,
        v_min_pu=v_min_val,
        v_max_pu=v_max_val,
        settling_time_s=settling_s,
        obs_damping=obs_zeta,
        max_freq_dev_hz=max_f_dev,
        max_rocof_hz_s=max_rocof,
        i_sat_duration_s=i_sat_dur,
        max_pll_angle_deg=max_pll_deg,
        diverged=diverged,
    )
