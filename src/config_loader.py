"""Central configuration loader for ASC-DGSI.

This module is the ONLY authorized reader of config/paper_targets.yaml in src/.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT_DIR / "config"


def _load_yaml(filename: str) -> dict[str, Any]:
    path = CONFIG_DIR / filename
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


@lru_cache(maxsize=1)
def load_system_config() -> dict[str, Any]:
    return _load_yaml("system.yaml")


@lru_cache(maxsize=1)
def load_normalization_config() -> dict[str, Any]:
    return _load_yaml("normalization.yaml")


@lru_cache(maxsize=1)
def load_labels_config() -> dict[str, Any]:
    return _load_yaml("labels.yaml")


@lru_cache(maxsize=1)
def load_actions_config() -> dict[str, Any]:
    return _load_yaml("actions.yaml")


@lru_cache(maxsize=1)
def load_calibration_config() -> dict[str, Any]:
    return _load_yaml("calibration.yaml")


@lru_cache(maxsize=1)
def load_paper_targets() -> dict[str, Any]:
    """Load reported paper benchmark targets (used ONLY for calibration & comparison)."""
    return _load_yaml("paper_targets.yaml")


def load_calibrated_config() -> dict[str, Any] | None:
    """Load frozen calibrated configuration if available."""
    path = CONFIG_DIR / "calibrated.yaml"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else None


def clear_config_caches() -> None:
    load_system_config.cache_clear()
    load_normalization_config.cache_clear()
    load_labels_config.cache_clear()
    load_actions_config.cache_clear()
    load_calibration_config.cache_clear()
    load_paper_targets.cache_clear()
