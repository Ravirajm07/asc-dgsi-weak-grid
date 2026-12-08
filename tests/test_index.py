"""Unit tests for Phase 4 normalization, layers, weights, security gates, and actions."""

from __future__ import annotations

import numpy as np
import pytest

from src.index.actions import recommend_action
from src.index.aggregator import (
    classify_score,
    compute_asc_dgsi,
    equal_weights,
    fit_weights_constrained,
)
from src.index.layers import LayerScores, compute_sci
from src.index.normalization import normalize_benefit, normalize_cost, sat
from src.index.pipeline import assess_scenario
from src.index.security_gates import evaluate_security_gates
from src.network import ScenarioConfig


def test_normalization_edge_cases() -> None:
    """Verify sat, N^+, N^-, inf cost, and degenerate range check."""
    assert sat(-0.5) == 0.0
    assert sat(0.5) == 0.5
    assert sat(1.5) == 1.0

    assert normalize_benefit(0.0, 1.0, 5.0) == 0.0
    assert normalize_benefit(1.0, 1.0, 5.0) == 0.0
    assert normalize_benefit(3.0, 1.0, 5.0) == 0.5
    assert normalize_benefit(5.0, 1.0, 5.0) == 1.0
    assert normalize_benefit(8.0, 1.0, 5.0) == 1.0

    assert normalize_cost(0.0, 1.0, 5.0) == 1.0
    assert normalize_cost(3.0, 1.0, 5.0) == 0.5
    assert normalize_cost(6.0, 1.0, 5.0) == 0.0
    assert normalize_cost(float("inf"), 1.0, 5.0) == 0.0

    with pytest.raises(ValueError):
        normalize_benefit(2.0, 5.0, 5.0)
    with pytest.raises(ValueError):
        normalize_cost(2.0, 6.0, 5.0)


def test_sci_zero_without_syncon_and_weight_renormalization() -> None:
    """Verify SCI == 0 when syncon_mvar == 0 and weights sum to 1 under fitting/ablation."""
    assert compute_sci(0.0, 1.5, 0.04, 0.25, 0.5) == 0.0
    assert compute_sci(300.0, 1.5, 0.04, 0.25, 0.5) > 0.0

    w_eq = equal_weights()
    assert np.isclose(np.sum(w_eq), 1.0)
    assert np.all(w_eq >= 0.0)

    rng = np.random.default_rng(7)
    x_mat = rng.uniform(0.1, 0.9, size=(60, 8))
    labels = ["Secure" if row.mean() > 0.65 else ("Acceptable" if row.mean() > 0.5 else ("Marginal" if row.mean() > 0.35 else "Critical")) for row in x_mat]
    w_fit = fit_weights_constrained(x_mat, labels)
    assert np.isclose(np.sum(w_fit), 1.0, atol=1e-9)
    assert np.all(w_fit >= 0.0)

    # Simulate ablation renormalization
    for drop_i in range(8):
        w_sub = np.delete(w_fit, drop_i)
        w_sub_norm = w_sub / np.sum(w_sub)
        assert np.isclose(np.sum(w_sub_norm), 1.0, atol=1e-12)


def test_security_gates_independent_of_numerical_score() -> None:
    """Verify security gates flag failed checks even when ASC-DGSI class would be Secure."""
    layers = LayerScores(0.9, 0.9, 0.9, 0.9, 0.9, 0.8, 0.8, 0.8)
    score = compute_asc_dgsi(layers, equal_weights())
    assert classify_score(score) == "Secure"

    gates = evaluate_security_gates(
        v_pu=1.02,
        i_conv_pu=0.95,
        is_small_signal_stable=False,
        zeta_min=-0.01,
        eta_imp=0.05,
        nyquist_passed=False,
        scr_eff=2.5,
        delay_ms=20.0,
    )
    assert not gates.all_passed
    assert not gates.eigenvalue_ok
    assert not gates.nyquist_ok
    assert len(gates.failed_checks) >= 2


def test_end_to_end_pipeline_and_weakest_layer_action() -> None:
    """Verify Algorithm 1 pipeline runs cleanly on weak C4 and mitigated C6."""
    out4 = assess_scenario(ScenarioConfig(ires_penetration_pct=90.0, control_mode="GFL", syncon_mvar=0.0, delay_ms=45.0))
    out6 = assess_scenario(ScenarioConfig(ires_penetration_pct=90.0, control_mode="GFM", syncon_mvar=300.0, delay_ms=15.0))
    assert out4.layers.SCI == 0.0
    assert out6.layers.SCI > 0.0
    assert out6.asc_dgsi > out4.asc_dgsi
    act = recommend_action(out4.class_name, out4.layers, syncon_mvar=0.0)
    assert act.weakest_layer in ("AFLI", "VSI", "DSI", "HSI", "ISI", "CSI", "RPI")
    assert len(act.recommended_action) > 5
