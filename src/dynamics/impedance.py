"""Frequency-domain dq impedance modeling, minor-loop gain, eta_imp, and generalized Nyquist (Eqs. 25-28, 65-66)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config_loader import load_system_config
from src.dynamics.gfm_converter import converter_impedance_dq
from src.dynamics.grid_dae import CoupledPOIModel
from src.dynamics.syncon import syncon_impedance_dq


@dataclass
class ImpedanceResult:
    freqs_hz: np.ndarray
    z_grid_dq: np.ndarray
    z_conv_dq: np.ndarray
    l_mat: np.ndarray
    sigma_min_vals: np.ndarray
    eta_imp: float
    bode_mag_db: np.ndarray
    bode_phase_deg: np.ndarray
    nyquist_real: np.ndarray
    nyquist_imag: np.ndarray
    nyquist_encirclements: int
    nyquist_passed: bool


def grid_impedance_dq(
    s_vals: np.ndarray,
    model: CoupledPOIModel,
) -> np.ndarray:
    """Compute 2x2 dq grid impedance Z_g^{dq}(s) seen from POI (Thevenin || SynCon)."""
    n_f = len(s_vals)
    z_g = np.zeros((n_f, 2, 2), dtype=complex)
    l_th = model.x_th / model.w_s

    y_sc_arr = syncon_impedance_dq(s_vals, model.syncon_params, model.base_mva)

    for k, s in enumerate(s_vals):
        z_th_dq = np.array(
            [
                [model.r_th + s * l_th, -model.x_th],
                [model.x_th, model.r_th + s * l_th],
            ],
            dtype=complex,
        )
        y_tot = np.linalg.inv(z_th_dq) + y_sc_arr[k]
        z_g[k] = np.linalg.inv(y_tot)

    return z_g


def analyze_impedance(model: CoupledPOIModel) -> ImpedanceResult:
    """Evaluate L_p(s) = Z_g(s) Z_c(s)^{-1}, eta_imp (Eq. 27), Bode, and Generalized Nyquist."""
    dyn_cfg = load_system_config()["dynamics"]
    f_min = float(dyn_cfg["impedance_f_min_hz"])
    f_max = float(dyn_cfg["impedance_f_max_hz"])
    n_pts = int(dyn_cfg["impedance_n_points"])

    freqs_hz = np.logspace(np.log10(f_min), np.log10(f_max), n_pts)
    s_vals = 1j * 2.0 * np.pi * freqs_hz

    z_g = grid_impedance_dq(s_vals, model)
    z_c = converter_impedance_dq(
        s_vals=s_vals,
        mode=model.cfg.control_mode,
        gfl_params=model.gfl_params,
        gfm_params=model.gfm_params,
        hybrid_gfm_share=model.cfg.hybrid_gfm_share,
        v_poi_pu=model.v_p0,
        p_pu_sys=model.p_ibr0,
        q_pu_sys=model.q_ibr0,
        sys_base_mva=model.base_mva,
    )

    l_mat = np.zeros_like(z_g)
    sigma_min_vals = np.zeros(n_pts, dtype=float)
    dom_eig_l = np.zeros(n_pts, dtype=complex)
    det_return = np.zeros(n_pts, dtype=complex)

    eye2 = np.eye(2, dtype=complex)
    for k in range(n_pts):
        l_k = z_g[k] @ np.linalg.inv(z_c[k])
        l_mat[k] = l_k
        ret_k = eye2 + l_k
        svals = np.linalg.svd(ret_k, compute_uv=False)
        sigma_min_vals[k] = float(svals[-1])
        det_return[k] = complex(np.linalg.det(ret_k))

        # Dominant eigenlocus closest to (-1, j0) for Nyquist / Bode visualization
        eigs_k = np.linalg.eigvals(l_k)
        idx_dom = int(np.argmin(np.abs(1.0 + eigs_k)))
        dom_eig_l[k] = complex(eigs_k[idx_dom])

    eta_imp = float(np.min(sigma_min_vals))

    bode_mag_db = 20.0 * np.log10(np.maximum(np.abs(dom_eig_l), 1e-6))
    bode_phase_deg = np.rad2deg(np.unwrap(np.angle(dom_eig_l)))

    # Generalized Nyquist encirclement check over full conjugate symmetric contour (-omega -> +omega)
    det_full = np.concatenate([np.conj(det_return[::-1]), det_return])
    angles = np.unwrap(np.angle(det_full))
    # Net CW encirclements of origin by det(I + L(jw))
    net_cw = int(np.round(-(angles[-1] - angles[0]) / (2.0 * np.pi)))
    # Check both no clockwise encirclements of (-1,0) and positive minimum return-difference
    nyquist_passed = (net_cw <= 0) and (eta_imp > 0.05)

    return ImpedanceResult(
        freqs_hz=freqs_hz,
        z_grid_dq=z_g,
        z_conv_dq=z_c,
        l_mat=l_mat,
        sigma_min_vals=sigma_min_vals,
        eta_imp=eta_imp,
        bode_mag_db=bode_mag_db,
        bode_phase_deg=bode_phase_deg,
        nyquist_real=dom_eig_l.real,
        nyquist_imag=dom_eig_l.imag,
        nyquist_encirclements=net_cw,
        nyquist_passed=bool(nyquist_passed),
    )
