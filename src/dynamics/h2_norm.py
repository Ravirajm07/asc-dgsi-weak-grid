"""Continuous-time Lyapunov H2 norm ||G_zd||_2 with unstable-A guard (Eqs. 23-24, 62-63)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_continuous_lyapunov


@dataclass
class H2NormResult:
    h2_norm: float
    is_finite: bool
    is_stable: bool
    reason: str


def compute_h2_norm(
    A: np.ndarray,
    B_d: np.ndarray,
    C: np.ndarray,
    D_d: np.ndarray | None = None,
) -> H2NormResult:
    """Compute continuous-time H2 norm via AX + X A^T + B_d B_d^T = 0, ||G||_2 = sqrt(tr(C X C^T)).

    Per Section 2.3 (p. 12): unstable systems (any Re(lambda) >= 0) or nonzero direct feedthrough
    must NOT be assigned a finite continuous-time H2 norm.
    """
    eigvals = np.linalg.eigvals(A)
    max_real = float(np.max(eigvals.real))
    if max_real >= -1e-7:
        return H2NormResult(
            h2_norm=float("inf"),
            is_finite=False,
            is_stable=False,
            reason=f"Unstable or marginal state matrix (max Re(lambda)={max_real:.4e} >= 0)",
        )

    if D_d is not None and float(np.max(np.abs(D_d))) > 1e-6:
        return H2NormResult(
            h2_norm=float("inf"),
            is_finite=False,
            is_stable=True,
            reason="Nonzero direct feedthrough D_d != 0 yields infinite continuous-time H2 norm",
        )

    q_mat = B_d @ B_d.T
    # solve_continuous_lyapunov solves A X + X A^T = Q, so pass -q_mat
    X = solve_continuous_lyapunov(A, -q_mat)
    val_sq = float(np.trace(C @ X @ C.T).real)
    val_sq = max(val_sq, 0.0)
    return H2NormResult(
        h2_norm=float(np.sqrt(val_sq)),
        is_finite=True,
        is_stable=True,
        reason="OK",
    )
