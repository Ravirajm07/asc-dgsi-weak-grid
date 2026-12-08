"""Statistical evaluation, 30-batch 95% CIs, confusion matrices, and paired Wilcoxon tests (Table 10)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from scipy.stats import wilcoxon
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.config_loader import CONFIG_DIR
from src.evaluation.baselines import (
    BASELINE_SPECS,
    fit_monotone_thresholds,
    predict_from_thresholds,
)
from src.index.aggregator import (
    classify_score,
    compute_entropy_ahp_weights,
    fit_weights_constrained,
    get_weight_vector,
)
from src.index.layers import RawLayerInputs, compute_all_layers, get_effective_norm_config

LABELS_4CLASS = ["Secure", "Acceptable", "Marginal", "Critical"]


@dataclass
class MethodEvalResult:
    method: str
    accuracy_pct: float
    heldout_accuracy_pct: float
    misclass_pct: float
    std_pct: float
    ci_low: float
    ci_high: float
    runtime_s: float
    rank: int
    batch_accuracies: list[float]
    wilcoxon_p_vs_asc: float | None
    per_class: dict[str, dict[str, float]]
    confusion: list[list[int]]


def enrich_dataframe_with_layers(df: pd.DataFrame, norm_cfg: dict | None = None) -> pd.DataFrame:
    """Compute the 8 normalized layers on every scenario row in df."""
    cfg = norm_cfg or get_effective_norm_config()
    delay_max = float(cfg["security_gates"]["delay_max_ms"])

    layer_rows: list[dict[str, float]] = []
    for row in df.itertuples(index=False):
        raw = RawLayerInputs(
            afl_gva=float(row.afl_gva),
            scr=float(row.scr),
            wscr=float(row.wscr),
            v_pu=float(row.v_pu),
            vsf=float(row.vsf),
            vlr=float(row.vlr),
            zeta_min=float(row.zeta_min),
            h2_norm=float(row.h2_norm),
            eta_imp=float(row.eta_imp),
            delta_scr=float(row.delta_scr),
            delta_zeta=float(row.delta_zeta),
            delta_eta=float(row.delta_eta),
            delta_qsc_pu=float(row.delta_qsc_pu),
            syncon_mvar=float(row.syncon_mvar),
            pll_bw_hz=float(row.pll_bw_hz),
            f_nom_hz=float(row.f_nom_hz),
            delay_ms=float(row.delay_ms),
            delay_max_ms=delay_max,
            control_mode=str(row.control_mode),
            dq_misalign_rad=float(row.dq_misalign_rad),
            rho_local=float(row.rho_local),
            is_small_signal_stable=bool(row.is_small_signal_stable),
        )
        ls = compute_all_layers(raw, norm_cfg=cfg)
        layer_rows.append(ls.as_dict())

    layer_df = pd.DataFrame(layer_rows, index=df.index)
    out = df.copy()
    for col in layer_df.columns:
        out[col] = layer_df[col]
    return out


def predict_asc_dgsi_dataframe(
    df_with_layers: pd.DataFrame,
    weights: np.ndarray,
    norm_cfg: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ASC-DGSI scores and 4-class predictions (with independent instability fallback)."""
    cfg = norm_cfg or get_effective_norm_config()
    mat = df_with_layers[["AFLI", "VSI", "DSI", "HSI", "ISI", "SCI", "CSI", "RPI"]].to_numpy(dtype=float)
    scores = np.clip(mat @ weights, 0.0, 1.0)
    preds = np.array([classify_score(float(s), norm_cfg=cfg) for s in scores], dtype=object)

    # Failed stability gate -> Critical override
    unstable = ~df_with_layers["is_small_signal_stable"].to_numpy(dtype=bool)
    preds[unstable] = "Critical"
    return scores, preds


def _compute_batch_stats(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    batch_ids: np.ndarray,
    is_train: np.ndarray,
) -> tuple[float, float, float, float, float, list[float]]:
    unique_batches = sorted(np.unique(batch_ids).tolist())
    batch_accs: list[float] = []
    for b in unique_batches:
        m = batch_ids == b
        acc = float(np.mean(y_true[m] == y_pred[m]) * 100.0)
        batch_accs.append(acc)

    n_b = len(batch_accs)
    mean_acc = float(np.mean(batch_accs))
    std_acc = float(np.std(batch_accs, ddof=1)) if n_b > 1 else 0.0
    t_crit = float(student_t.ppf(0.975, df=max(n_b - 1, 1)))
    half_ci = t_crit * std_acc / np.sqrt(max(n_b, 1))

    test_mask = ~is_train
    heldout_acc = float(np.mean(y_true[test_mask] == y_pred[test_mask]) * 100.0) if np.any(test_mask) else mean_acc
    return mean_acc, heldout_acc, std_acc, mean_acc - half_ci, mean_acc + half_ci, batch_accs


def evaluate_all_methods(
    df: pd.DataFrame,
    norm_cfg: dict | None = None,
    weights_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run Table 10 comparative evaluation across ASC-DGSI and all 6 baselines + EMT timing."""
    cfg = norm_cfg or get_effective_norm_config()
    work = enrich_dataframe_with_layers(df, norm_cfg=cfg)

    y_true = work["true_label"].to_numpy(dtype=str)
    batch_ids = work["batch_id"].to_numpy(dtype=int)
    is_train = work["is_train"].to_numpy(dtype=bool)

    train_df = work.loc[is_train]
    layer_cols = ["AFLI", "VSI", "DSI", "HSI", "ISI", "SCI", "CSI", "RPI"]
    x_train = train_df[layer_cols].to_numpy(dtype=float)
    y_train = train_df["true_label"].to_numpy(dtype=str)

    w_equal = get_weight_vector("equal")
    w_entropy = compute_entropy_ahp_weights(x_train)
    if weights_override is not None:
        w_fitted = weights_override
    elif (CONFIG_DIR / "calibrated.yaml").exists():
        w_fitted = get_weight_vector("fitted")
    else:
        w_fitted = fit_weights_constrained(x_train, y_train)

    asc_scores, asc_preds = predict_asc_dgsi_dataframe(work, w_fitted, norm_cfg=cfg)
    eq_scores, eq_preds = predict_asc_dgsi_dataframe(work, w_equal, norm_cfg=cfg)
    ent_scores, ent_preds = predict_asc_dgsi_dataframe(work, w_entropy, norm_cfg=cfg)

    # Runtime accounting (per scenario):
    # Stage I selective screening skips dynamic/impedance evaluation on strong POIs (is_weak_poi == False)
    weak_mask = work["is_weak_poi"].to_numpy(dtype=bool)
    t_static = work["time_static_s"].to_numpy(dtype=float)
    t_eig = work["time_eig_s"].to_numpy(dtype=float)
    t_h2 = work["time_h2_s"].to_numpy(dtype=float)
    t_imp = work["time_imp_s"].to_numpy(dtype=float)
    t_emt = work["time_emt_s"].to_numpy(dtype=float)

    rt_scr = float(np.mean(t_static) * 0.5)
    rt_wscr = float(np.mean(t_static) * 0.75)
    rt_eig = float(np.mean(t_static + t_eig))
    rt_h2 = float(np.mean(t_static + t_eig + t_h2))
    rt_imp = float(np.mean(t_static + t_eig + t_imp))
    rt_syncon = float(np.mean(t_static))
    rt_emt = float(np.mean(t_emt))
    rt_asc = float(np.mean(t_static + np.where(weak_mask, t_eig + t_h2 + t_imp, 0.0)))

    runtime_map = {
        "SCR": rt_scr,
        "WSCR": rt_wscr,
        "Eigenvalue-only": rt_eig,
        "H2-only": rt_h2,
        "Impedance-only": rt_imp,
        "SynCon-only": rt_syncon,
        "Full EMT screening": rt_emt,
        "Proposed ASC-DGSI": rt_asc,
    }

    asc_mean, asc_hold, asc_std, asc_lo, asc_hi, asc_batches = _compute_batch_stats(
        y_true, asc_preds, batch_ids, is_train
    )

    raw_results: list[MethodEvalResult] = []
    for name, col, higher_better in BASELINE_SPECS:
        thr = fit_monotone_thresholds(train_df[col].to_numpy(dtype=float), y_train, col, higher_is_better=higher_better)
        preds = predict_from_thresholds(work, thr)
        m_acc, h_acc, std_a, lo, hi, b_accs = _compute_batch_stats(y_true, preds, batch_ids, is_train)

        # Paired Wilcoxon signed-rank test across 30 batches
        diff = np.array(asc_batches) - np.array(b_accs)
        if np.any(np.abs(diff) > 1e-12):
            _, p_val = wilcoxon(asc_batches, b_accs, alternative="greater")
            p_val_f = float(p_val)
        else:
            p_val_f = 1.0

        pr, rc, f1, _ = precision_recall_fscore_support(
            y_true, preds, labels=LABELS_4CLASS, zero_division=0
        )
        per_cls = {
            lbl: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i])}
            for i, lbl in enumerate(LABELS_4CLASS)
        }
        cm = confusion_matrix(y_true, preds, labels=LABELS_4CLASS).tolist()

        raw_results.append(
            MethodEvalResult(
                method=name,
                accuracy_pct=m_acc,
                heldout_accuracy_pct=h_acc,
                misclass_pct=100.0 - m_acc,
                std_pct=std_a,
                ci_low=lo,
                ci_high=hi,
                runtime_s=runtime_map[name],
                rank=0,
                batch_accuracies=b_accs,
                wilcoxon_p_vs_asc=p_val_f,
                per_class=per_cls,
                confusion=cm,
            )
        )

    # Add ASC-DGSI result
    pr, rc, f1, _ = precision_recall_fscore_support(y_true, asc_preds, labels=LABELS_4CLASS, zero_division=0)
    per_cls_asc = {
        lbl: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i])}
        for i, lbl in enumerate(LABELS_4CLASS)
    }
    cm_asc = confusion_matrix(y_true, asc_preds, labels=LABELS_4CLASS).tolist()
    raw_results.append(
        MethodEvalResult(
            method="Proposed ASC-DGSI",
            accuracy_pct=asc_mean,
            heldout_accuracy_pct=asc_hold,
            misclass_pct=100.0 - asc_mean,
            std_pct=asc_std,
            ci_low=asc_lo,
            ci_high=asc_hi,
            runtime_s=rt_asc,
            rank=0,
            batch_accuracies=asc_batches,
            wilcoxon_p_vs_asc=None,
            per_class=per_cls_asc,
            confusion=cm_asc,
        )
    )

    # Rank by descending mean accuracy
    sorted_by_acc = sorted(raw_results, key=lambda r: r.accuracy_pct, reverse=True)
    for rk, item in enumerate(sorted_by_acc, start=1):
        item.rank = rk

    eq_acc = float(np.mean(y_true == eq_preds) * 100.0)
    ent_acc = float(np.mean(y_true == ent_preds) * 100.0)

    return {
        "results": raw_results,
        "emt_runtime_s": rt_emt,
        "weak_poi_fraction": float(np.mean(weak_mask)),
        "weights_equal": w_equal.tolist(),
        "weights_entropy": w_entropy.tolist(),
        "weights_fitted": w_fitted.tolist(),
        "equal_weight_accuracy_pct": eq_acc,
        "entropy_weight_accuracy_pct": ent_acc,
        "enriched_df": work,
        "asc_scores": asc_scores,
        "asc_preds": asc_preds,
    }
