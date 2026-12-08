"""Numerical linearization, eigenvalues, damping ratio, and participation factors (Eqs. 19-22, 58-60)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config_loader import load_system_config
from src.dynamics.grid_dae import CoupledPOIModel


@dataclass
class ModeInfo:
    eigenvalue: complex
    sigma: float
    omega_rad_s: float
    freq_hz: float
    damping_ratio: float
    dominant_states: list[str]
    mode_label: str


@dataclass
class SmallSignalResult:
    A: np.ndarray
    B_d: np.ndarray
    C: np.ndarray
    D_d: np.ndarray
    eigenvalues: np.ndarray
    modes: list[ModeInfo]
    zeta_min: float
    max_real_part: float
    is_stable: bool
    state_names: list[str]


def _classify_mode_label(top_states: list[str]) -> str:
    joined = " ".join(top_states)
    if "gfl_" in joined:
        if "zd" in joined:
            return "PLL / Cyber-Delay Mode"
        if "id" in joined or "iq" in joined:
            return "Converter Current-Loop Mode"
        return "PLL / Weak-Grid Mode"
    if "gfm_" in joined:
        return "GFM VSG Mode"
    if "sc_" in joined:
        return "SynCon Electromechanical / AVR"
    if "sg_" in joined:
        return "System SG Electromechanical"
    return "Coupled POI Mode"


def linearize_and_analyze(model: CoupledPOIModel, eps: float = 1e-6) -> SmallSignalResult:
    """Linearize coupled POI DAE by central differences (Eqs. 19-20) and compute modes (Eqs. 21-22)."""
    osc_min = float(load_system_config()["dynamics"]["osc_freq_min_rad_s"])

    x0 = model.x0.copy()
    d0 = np.zeros(3, dtype=float)
    n_x = len(x0)
    n_d = len(d0)

    _, z0 = model.rhs_and_outputs(x0, d0)
    n_z = len(z0)

    A = np.zeros((n_x, n_x), dtype=float)
    C = np.zeros((n_z, n_x), dtype=float)
    for j in range(n_x):
        dx = np.zeros(n_x, dtype=float)
        h = eps * max(1.0, abs(x0[j]))
        dx[j] = h
        f_p, z_p = model.rhs_and_outputs(x0 + dx, d0)
        f_m, z_m = model.rhs_and_outputs(x0 - dx, d0)
        A[:, j] = (f_p - f_m) / (2.0 * h)
        C[:, j] = (z_p - z_m) / (2.0 * h)

    B_d = np.zeros((n_x, n_d), dtype=float)
    D_d = np.zeros((n_z, n_d), dtype=float)
    for j in range(n_d):
        dd = np.zeros(n_d, dtype=float)
        dd[j] = eps
        f_p, z_p = model.rhs_and_outputs(x0, d0 + dd)
        f_m, z_m = model.rhs_and_outputs(x0, d0 - dd)
        B_d[:, j] = (f_p - f_m) / (2.0 * eps)
        D_d[:, j] = (z_p - z_m) / (2.0 * eps)

    # Note: d_load enters the algebraic network equation, producing tiny numerical D_d;
    # zeroing direct feedthrough <= 1e-8 or applying strict-proper output ensures exact Lyapunov H2.
    # For pure disturbance inputs dP_IBR and d_theta_PLL, D_d is identically zero.
    # If load step enters algebraic V_p directly, filter it with fast 5 ms load lag inside B_d if desired,
    # or check D_d norm in h2_norm.py.
    eigvals, right_vecs = np.linalg.eig(A)
    try:
        left_vecs = np.linalg.inv(right_vecs).T
    except np.linalg.LinAlgError:
        left_vecs = np.linalg.pinv(right_vecs).T

    modes: list[ModeInfo] = []
    osc_zetas: list[float] = []
    for k, lam in enumerate(eigvals):
        sigma = float(lam.real)
        omega = float(lam.imag)
        mag = float(np.hypot(sigma, omega))
        zeta = (-sigma / mag) if mag > 1e-12 else 1.0

        # Participation factors p_ik = |v_ik * w_ik|
        pf_k = np.abs(right_vecs[:, k] * left_vecs[:, k])
        pf_sum = float(np.sum(pf_k))
        if pf_sum > 1e-12:
            pf_k = pf_k / pf_sum
        top_idx = np.argsort(pf_k)[::-1][:2]
        dom_states = [model.active_names[idx] for idx in top_idx]

        modes.append(
            ModeInfo(
                eigenvalue=complex(lam),
                sigma=sigma,
                omega_rad_s=omega,
                freq_hz=abs(omega) / (2.0 * np.pi),
                damping_ratio=float(zeta),
                dominant_states=dom_states,
                mode_label=_classify_mode_label(dom_states),
            )
        )
        if omega > osc_min:
            osc_zetas.append(float(zeta))

    max_real = float(np.max(eigvals.real))
    zeta_min = float(min(osc_zetas)) if osc_zetas else float(min(m.damping_ratio for m in modes))

    return SmallSignalResult(
        A=A,
        B_d=B_d,
        C=C,
        D_d=D_d,
        eigenvalues=eigvals,
        modes=modes,
        zeta_min=zeta_min,
        max_real_part=max_real,
        is_stable=(max_real < -1e-6),
        state_names=model.active_names,
    )
