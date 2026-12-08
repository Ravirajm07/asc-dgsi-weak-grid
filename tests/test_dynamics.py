"""Unit and physics tests for Phase 2 dynamic DAE, small-signal, H2, dq impedance, and time-domain solver."""

from __future__ import annotations

import control
import numpy as np

from src.dynamics import (
    CoupledPOIModel,
    analyze_impedance,
    compute_h2_norm,
    linearize_and_analyze,
    simulate_disturbance,
)
from src.network import (
    ScenarioConfig,
    build_modified_case39,
    compute_penetration_ratios,
    compute_short_circuit,
    solve_powerflow,
)


def _build_coupled(cfg: ScenarioConfig) -> CoupledPOIModel:
    net, meta = build_modified_case39(cfg)
    pf = solve_powerflow(net, meta)
    sc = compute_short_circuit(pf, meta)
    rho_sys, _ = compute_penetration_ratios(net, meta, sc.z_bus_sc_pu, meta.study_poi_bus_idx)
    return CoupledPOIModel.from_operating_point(cfg, pf, sc, meta, rho_sys)


def test_equilibrium_and_h2_against_python_control() -> None:
    """Verify DAE equilibrium f(x0)=0 and H2 norm exact agreement with python-control."""
    for cfg in [
        ScenarioConfig(ires_penetration_pct=25.0, control_mode="GFL", syncon_mvar=0.0),
        ScenarioConfig(ires_penetration_pct=90.0, control_mode="GFL", syncon_mvar=300.0),
        ScenarioConfig(ires_penetration_pct=90.0, control_mode="GFM", syncon_mvar=300.0),
        ScenarioConfig(ires_penetration_pct=75.0, control_mode="HYB", syncon_mvar=100.0),
    ]:
        model = _build_coupled(cfg)
        dx0, _ = model.rhs_and_outputs(model.x0)
        assert float(np.max(np.abs(dx0))) < 1e-8

        ss_res = linearize_and_analyze(model)
        assert ss_res.is_stable
        h2_res = compute_h2_norm(ss_res.A, ss_res.B_d, ss_res.C, ss_res.D_d)
        assert h2_res.is_finite and h2_res.is_stable

        sys_lti = control.ss(ss_res.A, ss_res.B_d, ss_res.C, np.zeros_like(ss_res.D_d))
        h2_ctrl = float(control.norm(sys_lti, p=2))
        assert np.isclose(h2_res.h2_norm, h2_ctrl, rtol=1e-5)


def test_unstable_a_returns_flag_not_finite_number() -> None:
    """Verify unstable state matrix A triggers finite=False flag rather than returning a number."""
    A_unstable = np.array([[0.2, 1.0], [-1.0, 0.2]], dtype=float)
    B_d = np.array([[1.0], [0.0]], dtype=float)
    C = np.array([[1.0, 0.0]], dtype=float)
    D_d = np.zeros((1, 1), dtype=float)

    res = compute_h2_norm(A_unstable, B_d, C, D_d)
    assert not res.is_stable
    assert not res.is_finite
    assert not np.isfinite(res.h2_norm)


def test_analytic_sigma_min_impedance_margin() -> None:
    """Verify sigma_min(I + L) matches analytical singular value on a 2x2 matrix."""
    z_g = np.array([[0.3, -0.4], [0.4, 0.3]], dtype=complex)
    z_c = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex)
    l_mat = z_g @ np.linalg.inv(z_c)
    ret = np.eye(2, dtype=complex) + l_mat
    # Eigenvalues of ret are (1.3 +/- j*0.4), singular values equal |1.3 +/- j*0.4|
    expected_sigma_min = float(np.hypot(1.3, 0.4))
    computed_sigma_min = float(np.linalg.svd(ret, compute_uv=False)[-1])
    assert np.isclose(computed_sigma_min, expected_sigma_min, rtol=1e-10)


def test_c1_to_c6_dynamic_and_impedance_trends() -> None:
    """Verify zeta_min, H2 norm, eta_imp, and time-domain overshoot trends across C1-C6."""
    configs = [
        ScenarioConfig(ires_penetration_pct=25.0, control_mode="GFL", syncon_mvar=0.0, delay_ms=25.0),
        ScenarioConfig(ires_penetration_pct=50.0, control_mode="GFL", syncon_mvar=0.0, delay_ms=30.0),
        ScenarioConfig(ires_penetration_pct=75.0, control_mode="GFL", syncon_mvar=0.0, delay_ms=35.0),
        ScenarioConfig(ires_penetration_pct=90.0, control_mode="GFL", syncon_mvar=0.0, delay_ms=45.0),
        ScenarioConfig(ires_penetration_pct=90.0, control_mode="GFL", syncon_mvar=300.0, delay_ms=40.0),
        ScenarioConfig(ires_penetration_pct=90.0, control_mode="GFM", syncon_mvar=300.0, delay_ms=15.0),
    ]
    zetas, h2s, etas = [], [], []
    for cfg in configs:
        m = _build_coupled(cfg)
        ss = linearize_and_analyze(m)
        h2 = compute_h2_norm(ss.A, ss.B_d, ss.C, ss.D_d)
        imp = analyze_impedance(m)
        zetas.append(ss.zeta_min)
        h2s.append(h2.h2_norm)
        etas.append(imp.eta_imp)

    # Degradation C1 -> C4
    assert zetas[0] > zetas[1] > zetas[2] > zetas[3]
    assert h2s[0] < h2s[1] < h2s[2] < h2s[3]
    assert etas[0] > etas[1] > etas[2] > etas[3]

    # Recovery C4 -> C5 -> C6
    assert zetas[4] > zetas[3] and zetas[5] > zetas[4]
    assert h2s[4] < h2s[3] and h2s[5] < h2s[4]
    assert etas[4] > etas[3] and etas[5] > etas[4]

    # Time-domain disturbance check on C4 vs C6
    td4 = simulate_disturbance(_build_coupled(configs[3]), disturbance_type="ibr_step")
    td6 = simulate_disturbance(_build_coupled(configs[5]), disturbance_type="ibr_step")
    assert not td6.diverged
    assert td6.max_v_dev_pu < td4.max_v_dev_pu or td6.obs_damping > td4.obs_damping
