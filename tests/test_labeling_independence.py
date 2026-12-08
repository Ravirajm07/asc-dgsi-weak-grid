"""Verify reference stability labeling is strictly independent of ASC-DGSI layers."""

from __future__ import annotations

import ast
from pathlib import Path

from src.config_loader import ROOT_DIR
from src.data_gen.labeling import classify_time_domain_waveforms
from src.dynamics.time_domain import TimeDomainResult


def test_labeling_module_never_imports_index() -> None:
    """Ensure src/data_gen/labeling.py does not import src.index or reference layer names."""
    path = ROOT_DIR / "src" / "data_gen" / "labeling.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "src.index" not in alias.name
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "src.index" not in node.module
    for forbidden in ("AFLI", "VSI", "DSI", "HSI", "ISI", "SCI", "CSI", "RPI", "asc_dgsi"):
        assert forbidden not in source


def test_independent_waveform_classifier_tiers() -> None:
    """Verify physical criteria map waveforms to Secure / Acceptable / Marginal / Critical."""
    base = TimeDomainResult(
        t_s=None,  # type: ignore[arg-type]
        v_pu=None,  # type: ignore[arg-type]
        freq_hz=None,  # type: ignore[arg-type]
        delta_pll_deg=None,  # type: ignore[arg-type]
        i_conv_pu=None,  # type: ignore[arg-type]
        max_v_dev_pu=0.03,
        v_min_pu=0.98,
        v_max_pu=1.03,
        settling_time_s=0.9,
        obs_damping=0.11,
        max_freq_dev_hz=0.10,
        max_rocof_hz_s=0.20,
        i_sat_duration_s=0.0,
        max_pll_angle_deg=15.0,
        diverged=False,
    )
    lbl, _, _ = classify_time_domain_waveforms([base])
    assert lbl == "Secure"

    marginal = TimeDomainResult(**{**base.__dict__, "obs_damping": 0.04, "v_max_pu": 1.11, "max_v_dev_pu": 0.12})
    lbl_m, _, _ = classify_time_domain_waveforms([marginal])
    assert lbl_m == "Marginal"

    crit = TimeDomainResult(**{**base.__dict__, "diverged": True})
    lbl_c, _, _ = classify_time_domain_waveforms([crit])
    assert lbl_c == "Critical"
