"""ASC-DGSI aggregation, equal/entropy-AHP/fitted weighting, and classification (Eqs. 39-41, 50-52, 78-80)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from src.index.layers import LayerScores, get_effective_norm_config

LAYER_NAMES = ("AFLI", "VSI", "DSI", "HSI", "ISI", "SCI", "CSI", "RPI")


def equal_weights() -> np.ndarray:
    """Return uniform 1/8 weight vector."""
    return np.full(8, 1.0 / 8.0, dtype=float)


def get_weight_vector(scheme: str = "fitted", custom_weights: list[float] | np.ndarray | None = None) -> np.ndarray:
    """Resolve normalized weight vector (w >= 0, sum(w) = 1)."""
    if custom_weights is not None:
        w = np.maximum(np.asarray(custom_weights, dtype=float), 0.0)
        s = float(np.sum(w))
        return (w / s) if s > 1e-12 else equal_weights()

    cfg = get_effective_norm_config()["layer_weights"]
    if scheme == "equal":
        return equal_weights()
    if scheme in ("entropy", "ahp", "entropy_ahp"):
        w = np.asarray(cfg["ahp_prior"], dtype=float)
    else:
        w = np.asarray(cfg["fitted"], dtype=float)
    w = np.maximum(w, 0.0)
    return w / float(np.sum(w))


def compute_entropy_ahp_weights(layer_matrix: np.ndarray, ahp_prior: np.ndarray | None = None) -> np.ndarray:
    """Compute Shannon-entropy weights blended with AHP prior (Section 3.4)."""
    x = np.clip(np.asarray(layer_matrix, dtype=float), 1e-9, 1.0)
    col_sums = np.sum(x, axis=0, keepdims=True)
    p = x / np.maximum(col_sums, 1e-12)
    n = x.shape[0]
    k = 1.0 / max(np.log(max(n, 2)), 1e-12)
    entropy = -k * np.sum(p * np.log(np.maximum(p, 1e-12)), axis=0)
    div = np.maximum(1.0 - entropy, 1e-6)
    w_ent = div / float(np.sum(div))

    if ahp_prior is None:
        ahp_prior = np.asarray(get_effective_norm_config()["layer_weights"]["ahp_prior"], dtype=float)
    w_blend = 0.5 * w_ent + 0.5 * (ahp_prior / float(np.sum(ahp_prior)))
    return w_blend / float(np.sum(w_blend))


def fit_weights_constrained(
    layer_matrix: np.ndarray,
    true_labels: list[str] | np.ndarray,
) -> np.ndarray:
    """Fit w >= 0, sum(w) = 1 on training split against independent time-domain labels."""
    norm_cfg = get_effective_norm_config()["classification"]
    target_map = {k: float(v) for k, v in norm_cfg["target_scores"].items()}
    x = np.asarray(layer_matrix, dtype=float)
    y_target = np.array([target_map.get(str(lbl), 0.50) for lbl in true_labels], dtype=float)

    t_sec = float(norm_cfg["secure_min"])
    t_acc = float(norm_cfg["acceptable_min"])
    t_mar = float(norm_cfg["marginal_min"])

    def _loss(w: np.ndarray) -> float:
        scores = x @ w
        mse = float(np.mean((scores - y_target) ** 2))
        # Soft ordinal boundary hinge penalty around thresholds
        pen = 0.0
        for lbl, lo, hi in [
            ("Secure", t_sec, 1.0),
            ("Acceptable", t_acc, t_sec),
            ("Marginal", t_mar, t_acc),
            ("Critical", 0.0, t_mar),
        ]:
            mask = np.array([str(t) == lbl for t in true_labels])
            if np.any(mask):
                s_sub = scores[mask]
                pen += float(np.mean(np.maximum(0.0, lo - s_sub) ** 2 + np.maximum(0.0, s_sub - hi) ** 2))
        return mse + 2.0 * pen

    w0 = equal_weights()
    bounds = [(0.02, 0.40)] * 8
    cons = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}
    res = minimize(_loss, w0, method="SLSQP", bounds=bounds, constraints=cons)
    w_opt = np.maximum(res.x if res.success else w0, 0.0)
    return w_opt / float(np.sum(w_opt))


def compute_asc_dgsi(layers: LayerScores | np.ndarray, weights: np.ndarray | list[float] | None = None) -> float:
    """Compute composite ASC-DGSI = sum(w_k * I_k) (Eqs. 39, 51, 79)."""
    vec = layers.as_array() if isinstance(layers, LayerScores) else np.asarray(layers, dtype=float)
    w = get_weight_vector("fitted", weights)
    val = float(np.dot(w, vec))
    return float(np.clip(val, 0.0, 1.0))


def classify_score(score: float, norm_cfg: dict | None = None) -> str:
    """Assign stability class C_p from Eq. (41), (80), Table 3."""
    cls_cfg = (norm_cfg or get_effective_norm_config())["classification"]
    if score >= float(cls_cfg["secure_min"]):
        return "Secure"
    if score >= float(cls_cfg["acceptable_min"]):
        return "Acceptable"
    if score >= float(cls_cfg["marginal_min"]):
        return "Marginal"
    return "Critical"
