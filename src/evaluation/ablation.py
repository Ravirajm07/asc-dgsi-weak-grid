"""Single-layer ablation study with weight renormalization on fixed labels and splits (Table 12)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import enrich_dataframe_with_layers, predict_asc_dgsi_dataframe
from src.index.aggregator import LAYER_NAMES, get_weight_vector
from src.index.layers import get_effective_norm_config


def run_ablation_study(
    df: pd.DataFrame,
    weights: np.ndarray | list[float] | None = None,
    norm_cfg: dict | None = None,
) -> list[dict[str, Any]]:
    """Remove one layer at a time, renormalize remaining weights, keep labels/splits fixed."""
    cfg = norm_cfg or get_effective_norm_config()
    work = df if all(c in df.columns for c in LAYER_NAMES) else enrich_dataframe_with_layers(df, norm_cfg=cfg)

    w_base = get_weight_vector("fitted", weights)
    y_true = work["true_label"].to_numpy(dtype=str)

    _, base_preds = predict_asc_dgsi_dataframe(work, w_base, norm_cfg=cfg)
    base_acc = float(np.mean(y_true == base_preds) * 100.0)

    rows: list[dict[str, Any]] = [
        {
            "removed_layer": "None",
            "accuracy_pct": base_acc,
            "drop_pp": 0.0,
            "error_increase_pp": 0.0,
            "renormalized_weights_sum": float(np.sum(w_base)),
        }
    ]

    for idx, layer_name in enumerate(LAYER_NAMES):
        w_abl = w_base.copy()
        w_abl[idx] = 0.0
        w_sum = float(np.sum(w_abl))
        if w_sum > 1e-12:
            w_abl = w_abl / w_sum

        _, preds = predict_asc_dgsi_dataframe(work, w_abl, norm_cfg=cfg)
        acc = float(np.mean(y_true == preds) * 100.0)
        drop = base_acc - acc
        rows.append(
            {
                "removed_layer": f"Without {layer_name}",
                "accuracy_pct": acc,
                "drop_pp": drop,
                "error_increase_pp": drop,
                "renormalized_weights_sum": float(np.sum(w_abl)),
            }
        )

    return rows
