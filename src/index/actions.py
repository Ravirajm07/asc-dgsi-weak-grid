"""Weakest-layer diagnosis and corrective action mapping (Eqs. 81-82, Tables 4 & 13)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.config_loader import load_actions_config
from src.index.layers import LayerScores


@dataclass
class ActionRecommendation:
    weakest_layer: str
    raw_argmin_layer: str
    class_name: str
    risk_level: str
    physical_meaning: str
    weak_grid_indication: str
    recommended_action: str
    class_action: str
    what_if_patch: dict[str, Any]


def diagnose_weakest_layer(layers: LayerScores, syncon_mvar: float = 0.0) -> tuple[str, str]:
    """Identify weakest layer via Eq. (81); note Section 4.3 SCI=0 convention when no SynCon."""
    d = layers.as_dict()
    raw_min = min(d, key=lambda k: d[k])
    if syncon_mvar <= 0.0:
        operational = {k: v for k, v in d.items() if k != "SCI"}
        op_min = min(operational, key=lambda k: operational[k])
        return op_min, raw_min
    return raw_min, raw_min


def recommend_action(
    class_name: str,
    layers: LayerScores,
    syncon_mvar: float = 0.0,
    delta_scr: float = 0.0,
    delta_zeta: float = 0.0,
    delta_eta: float = 0.0,
) -> ActionRecommendation:
    """Map weakest layer and stability class to operator corrective action (Eq. 82, Tables 4 & 13)."""
    act_cfg = load_actions_config()
    weakest, raw_min = diagnose_weakest_layer(layers, syncon_mvar=syncon_mvar)

    layer_info = act_cfg["layer_actions"][weakest]
    cls_info = act_cfg["class_matrix"][class_name]

    _ = (delta_scr, delta_zeta, delta_eta)
    return ActionRecommendation(
        weakest_layer=weakest,
        raw_argmin_layer=raw_min,
        class_name=class_name,
        risk_level=str(cls_info["risk_level"]),
        physical_meaning=str(layer_info["physical_meaning"]),
        weak_grid_indication=str(layer_info["weak_grid_indication"]),
        recommended_action=str(layer_info["recommended_action"]),
        class_action=str(cls_info["recommended_action"]),
        what_if_patch=dict(layer_info["what_if_patch"]),
    )
