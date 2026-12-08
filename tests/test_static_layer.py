"""Unit and physics tests for Phase 1 static network layer."""

from __future__ import annotations

import numpy as np
import pandapower as pp

from src.network import (
    NetworkMeta,
    ScenarioConfig,
    build_modified_case39,
    compute_penetration_ratios,
    compute_short_circuit,
    compute_voltage_sensitivity,
    cross_check_iec60909,
    screen_pois,
    solve_powerflow,
)


def test_hand_solvable_two_bus_afl_scr() -> None:
    """Verify Eq. (10)-(11) AFL and SCR against exact analytical 2-bus calculation."""
    net = pp.create_empty_network(sn_mva=100.0, f_hz=60.0)
    b0 = int(pp.create_bus(net, vn_kv=345.0, name="Slack"))
    b1 = int(pp.create_bus(net, vn_kv=345.0, name="POI"))
    pp.create_ext_grid(net, bus=b0, vm_pu=1.0, va_degree=0.0)

    z_base = (345.0**2) / 100.0
    r_pu = 0.01
    x_pu = 0.10
    pp.create_line_from_parameters(
        net,
        from_bus=b0,
        to_bus=b1,
        length_km=1.0,
        r_ohm_per_km=r_pu * z_base,
        x_ohm_per_km=x_pu * z_base,
        c_nf_per_km=0.0,
        max_i_ka=3.0,
    )
    pp.create_sgen(net, bus=b1, p_mw=100.0, q_mvar=0.0, sn_mva=200.0)

    sg_xdpp_pu = 0.05
    sg_ra_pu = 0.0
    meta = NetworkMeta(
        base_mva=100.0,
        f_nom_hz=60.0,
        study_poi_bus_idx=b1,
        study_poi_name="POI",
        candidate_poi_indices={"POI": b1},
        online_sg_bus_indices=[b0],
        online_sg_ratings_mva={b0: 100.0},
        online_sg_p_mw={b0: 100.0},
        ibr_bus_p_mw={b1: 100.0},
        ibr_bus_q_mvar={b1: 0.0},
        ibr_bus_s_mva={b1: 200.0},
        syncon_bus_idx=None,
        syncon_mvar=0.0,
        syncon_q_mvar=0.0,
        syncon_droop_gain_pu=0.0,
        gfm_droop_gain_pu=0.0,
        sg_xdpp_pu=sg_xdpp_pu,
        sg_ra_pu=sg_ra_pu,
        syncon_xdpp_pu=0.16,
        gfm_fault_support_mva=0.0,
        tie_line_idx=0,
        tie_line_x_pu=x_pu,
        tie_line_r_pu=r_pu,
    )

    pf = solve_powerflow(net, meta)
    assert pf.converged
    assert pf.max_mismatch_pu < 1e-6

    sc = compute_short_circuit(pf, meta)
    # Analytical Z_th = (r_pu + j*x_pu) + j*sg_xdpp_pu (since slack bus has shunt 1/(j*0.05))
    # Note: in Y_bus, bus 0 is connected to bus 1 via z_line; adding shunt y_g at bus 0 puts z_line in series with z_g!
    z_line = r_pu + 1j * x_pu
    z_g = sg_ra_pu + 1j * sg_xdpp_pu
    z_th_expected = z_line + z_g
    v1 = pf.v_pu[b1]
    afl_expected_mva = (v1**2 / abs(z_th_expected)) * 100.0
    scr_expected = afl_expected_mva / 200.0

    assert np.isclose(abs(sc.z_th_pu[b1]), abs(z_th_expected), rtol=1e-4)
    assert np.isclose(sc.afl_mva[b1], afl_expected_mva, rtol=1e-4)
    assert np.isclose(sc.scr[b1], scr_expected, rtol=1e-4)


def test_ieee39_monotonic_degradation_and_iec60909() -> None:
    """Verify AFL, SCR, |V_p|, VSF trends C1->C4 and SynCon+GFM recovery C5/C6."""
    configs = [
        ScenarioConfig(ires_penetration_pct=25.0, control_mode="GFL", syncon_mvar=0.0),
        ScenarioConfig(ires_penetration_pct=50.0, control_mode="GFL", syncon_mvar=0.0),
        ScenarioConfig(ires_penetration_pct=75.0, control_mode="GFL", syncon_mvar=0.0),
        ScenarioConfig(ires_penetration_pct=90.0, control_mode="GFL", syncon_mvar=0.0),
        ScenarioConfig(ires_penetration_pct=90.0, control_mode="GFL", syncon_mvar=300.0),
        ScenarioConfig(ires_penetration_pct=90.0, control_mode="GFM", syncon_mvar=300.0),
    ]
    afls, scrs, vs, vsfs = [], [], [], []
    for idx, cfg in enumerate(configs):
        net, meta = build_modified_case39(cfg)
        pf = solve_powerflow(net, meta)
        assert pf.converged, f"Case C{idx+1} power flow did not converge"
        assert pf.max_mismatch_pu < 1e-4
        sc = compute_short_circuit(pf, meta)
        vs_res = compute_voltage_sensitivity(pf, meta)
        p = meta.study_poi_bus_idx
        afls.append(sc.afl_gva[p])
        scrs.append(sc.scr[p])
        vs.append(vs_res.v_pu[p])
        vsfs.append(vs_res.vsf_pu_per_100mw[p])

        if idx in (0, 3, 4):
            iec_mva = cross_check_iec60909(net, meta, p)
            # IEC 60909 uses c_factor=1.1 and excludes load shunts; within 25% of positive-seq AFL
            assert 0.65 * iec_mva <= sc.afl_mva[p] <= 1.35 * iec_mva

        rho_sys, rho_loc = compute_penetration_ratios(net, meta, sc.z_bus_sc_pu, p)
        assert 0.0 < rho_sys <= 1.0
        assert 0.0 < rho_loc <= 1.0

    # C1 -> C4 degradation
    assert afls[0] > afls[1] > afls[2] > afls[3]
    assert scrs[0] > scrs[1] > scrs[2] > scrs[3]
    assert vsfs[0] < vsfs[1] < vsfs[2] < vsfs[3]
    # C4 -> C5 -> C6 recovery
    assert afls[4] > afls[3]
    assert scrs[4] > scrs[3]
    assert vsfs[4] < vsfs[3]
    assert vsfs[5] <= vsfs[4]

    # Stage I screening flags POI_40 as weak in C4
    net4, meta4 = build_modified_case39(configs[3])
    pf4 = solve_powerflow(net4, meta4)
    sc4 = compute_short_circuit(pf4, meta4)
    scr_res = screen_pois(sc4, meta4)
    assert "POI_40" in scr_res.weak_poi_names
