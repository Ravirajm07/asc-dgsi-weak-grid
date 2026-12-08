"""Single-metric baseline classifiers (SCR, WSCR, Eigenvalue-only, H2-only, Impedance-only, SynCon-only)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CLASS_ORDER = ("Critical", "Marginal", "Acceptable", "Secure")


@dataclass
class MonotoneThresholds:
    metric: str
    higher_is_better: bool
    t_marginal: float
    t_acceptable: float
    t_secure: float


def fit_monotone_thresholds(
    values: np.ndarray,
    labels: np.ndarray | list[str],
    metric: str,
    higher_is_better: bool = True,
    n_grid: int = 24,
) -> MonotoneThresholds:
    """Fit 3 ordered thresholds on training split maximizing 4-class accuracy."""
    x = np.asarray(values, dtype=float)
    y = np.asarray(labels, dtype=str)

    # Replace infinities safely for quantile grid search
    finite_x = x[np.isfinite(x)]
    if len(finite_x) < 10:
        return MonotoneThresholds(metric, higher_is_better, 0.25, 0.50, 0.75)

    score_dir = x if higher_is_better else -x
    finite_dir = score_dir[np.isfinite(score_dir)]
    qs = np.linspace(0.08, 0.90, n_grid)
    cands = np.unique(np.quantile(finite_dir, qs))
    if len(cands) < 4:
        cands = np.linspace(float(np.min(finite_dir)), float(np.max(finite_dir)), 10)

    y_int = np.array([CLASS_ORDER.index(lbl) if lbl in CLASS_ORDER else 0 for lbl in y], dtype=int)

    # Fast vectorized search over (t1 < t2 < t3) using prefix sums on sorted values
    order = np.argsort(score_dir)
    s_sorted = score_dir[order]
    y_sorted = y_int[order]
    n = len(s_sorted)

    # Precompute cumulative counts of each class 0,1,2,3
    cum = np.zeros((4, n + 1), dtype=int)
    for c in range(4):
        cum[c, 1:] = np.cumsum(y_sorted == c)

    # Map candidate thresholds to split indices
    split_idxs = np.unique(np.searchsorted(s_sorted, cands, side="left"))
    split_idxs = split_idxs[(split_idxs > 0) & (split_idxs < n)]

    best_acc = -1
    best_idx = (max(1, n // 4), max(2, n // 2), max(3, 3 * n // 4))

    for i1 in split_idxs:
        c0 = cum[0, i1]
        for i2 in split_idxs:
            if i2 <= i1:
                continue
            c1 = cum[1, i2] - cum[1, i1]
            for i3 in split_idxs:
                if i3 <= i2:
                    continue
                corr = c0 + c1 + (cum[2, i3] - cum[2, i2]) + (cum[3, n] - cum[3, i3])
                if corr > best_acc:
                    best_acc = corr
                    best_idx = (i1, i2, i3)

    t1 = float(s_sorted[best_idx[0]])
    t2 = float(s_sorted[best_idx[1]])
    t3 = float(s_sorted[best_idx[2]])
    if not higher_is_better:
        # Map back to original raw metric space: score_dir = -x, so raw thresholds invert sign
        t1, t2, t3 = -t1, -t2, -t3

    return MonotoneThresholds(
        metric=metric,
        higher_is_better=higher_is_better,
        t_marginal=t1,
        t_acceptable=t2,
        t_secure=t3,
    )


def predict_from_thresholds(df: pd.DataFrame, thr: MonotoneThresholds) -> np.ndarray:
    """Predict 4-class labels using fitted monotone thresholds and physical security fallbacks."""
    x = df[thr.metric].to_numpy(dtype=float)
    preds = np.empty(len(x), dtype=object)

    if thr.higher_is_better:
        for i, val in enumerate(x):
            if not np.isfinite(val):
                preds[i] = "Critical"
            elif val >= thr.t_secure:
                preds[i] = "Secure"
            elif val >= thr.t_acceptable:
                preds[i] = "Acceptable"
            elif val >= thr.t_marginal:
                preds[i] = "Marginal"
            else:
                preds[i] = "Critical"
    else:
        for i, val in enumerate(x):
            if not np.isfinite(val):
                preds[i] = "Critical"
            elif val <= thr.t_secure:
                preds[i] = "Secure"
            elif val <= thr.t_acceptable:
                preds[i] = "Acceptable"
            elif val <= thr.t_marginal:
                preds[i] = "Marginal"
            else:
                preds[i] = "Critical"

    # Security gate for eigenvalue/impedance methods if unstable/encircled
    if thr.metric == "zeta_min" and "is_small_signal_stable" in df.columns:
        unstable = ~df["is_small_signal_stable"].to_numpy(dtype=bool)
        preds[unstable] = "Critical"
    if thr.metric == "eta_imp" and "nyquist_passed" in df.columns:
        nyq_fail = ~df["nyquist_passed"].to_numpy(dtype=bool)
        preds[nyq_fail] = "Critical"

    return preds


BASELINE_SPECS: list[tuple[str, str, bool]] = [
    ("SCR", "scr", True),
    ("WSCR", "wscr", True),
    ("Eigenvalue-only", "zeta_min", True),
    ("H2-only", "h2_norm", False),
    ("Impedance-only", "eta_imp", True),
    ("SynCon-only", "SCI", True),
]
