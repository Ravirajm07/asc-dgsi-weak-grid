"""Thevenin impedance, AFL, SCR, WSCR, SynCon effective SCR, and IEC 60909 check (Eqs. 10-11, 29-30, 68)."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandapower as pp
import pandapower.shortcircuit as sc

from src.config_loader import load_system_config
from src.network.ieee39 import NetworkMeta
from src.network.powerflow import PowerFlowResult


@dataclass
class ShortCircuitResult:
    """Short-circuit and grid-strength metrics at candidate POIs."""

    z_bus_sc_pu: np.ndarray
    z_th_pu: dict[int, complex]
    afl_mva: dict[int, float]
    afl_gva: dict[int, float]
    scr: dict[int, float]
    wscr: dict[int, float]
    afl_no_syncon_mva: dict[int, float]
    scr_no_syncon: dict[int, float]
    scr_eff_additive: dict[int, float]
    syncon_ssc_mva: float
    kappa_pc: dict[int, float]


def _build_y_sc(
    pf: PowerFlowResult,
    meta: NetworkMeta,
    include_syncon: bool,
    include_gfm: bool,
) -> np.ndarray:
    """Construct positive-sequence fault admittance matrix Y_sc (series Y + SG/SynCon behind X''d).

    Excludes passive line-charging shunt susceptances from the diagonal to align with
    standard positive-sequence short-circuit Z-bus / IEC 60909 conventions.
    """
    # Reconstruct series-only Ybus from off-diagonals (eliminates artificial 60 Hz LC charging distortion)
    y_off = pf.y_bus.copy()
    np.fill_diagonal(y_off, 0.0)
    y_sc = y_off.copy()
    np.fill_diagonal(y_sc, -np.sum(y_off, axis=1) + 1e-6)

    # Add subtransient admittances of all online synchronous generators (including slack)
    for g_bus in meta.online_sg_bus_indices:
        s_g_mva = meta.online_sg_ratings_mva.get(g_bus, 600.0)
        z_g_sys_pu = (meta.sg_ra_pu + 1j * meta.sg_xdpp_pu) * (meta.base_mva / max(s_g_mva, 1.0))
        y_sc[g_bus, g_bus] += 1.0 / z_g_sys_pu

    # Add SynCon subtransient admittance when connected (Eq. 29 + network recomputation)
    if include_syncon and meta.syncon_bus_idx is not None and meta.syncon_mvar > 0.0:
        z_sc_sys_pu = (0.004 + 1j * meta.syncon_xdpp_pu) * (meta.base_mva / meta.syncon_mvar)
        y_sc[meta.syncon_bus_idx, meta.syncon_bus_idx] += 1.0 / z_sc_sys_pu

    # Add bounded GFM virtual-source subtransient contribution when GFM/HYB is active
    if include_gfm and meta.gfm_fault_support_mva > 0.0:
        # GFM current-limited source equivalent at study POI
        z_gfm_sys_pu = (0.01 + 1j * 0.25) * (meta.base_mva / meta.gfm_fault_support_mva)
        y_sc[meta.study_poi_bus_idx, meta.study_poi_bus_idx] += 1.0 / z_gfm_sys_pu

    return y_sc


def compute_short_circuit(pf: PowerFlowResult, meta: NetworkMeta, scr_override: float | None = None) -> ShortCircuitResult:
    """Compute Z_th, AFL, SCR, WSCR, and SynCon effective SCR (exact & additive)."""
    y_sc_base = _build_y_sc(pf, meta, include_syncon=False, include_gfm=False)
    y_sc_full = _build_y_sc(pf, meta, include_syncon=True, include_gfm=True)

    z_bus_base = np.linalg.inv(y_sc_base)
    z_bus_full = np.linalg.inv(y_sc_full)

    all_pois = list(set(meta.candidate_poi_indices.values()) | {meta.study_poi_bus_idx})

    z_th_pu: dict[int, complex] = {}
    afl_mva: dict[int, float] = {}
    afl_gva: dict[int, float] = {}
    scr: dict[int, float] = {}
    afl_no_syncon_mva: dict[int, float] = {}
    scr_no_syncon: dict[int, float] = {}
    scr_eff_additive: dict[int, float] = {}
    kappa_pc: dict[int, float] = {}

    syncon_ssc_mva = 0.0
    if meta.syncon_bus_idx is not None and meta.syncon_mvar > 0.0:
        v_c = pf.v_pu[meta.syncon_bus_idx]
        # Eq. (29)
        syncon_ssc_mva = (v_c**2 / meta.syncon_xdpp_pu) * meta.syncon_mvar

    for p in all_pois:
        v_p = pf.v_pu[p]
        s_r_p = meta.ibr_bus_s_mva.get(p, meta.ibr_bus_s_mva.get(meta.study_poi_bus_idx, 800.0))

        z0 = complex(z_bus_base[p, p])
        zf = complex(z_bus_full[p, p])

        # Eq. (11) using common MVA base
        s_sc_0 = (v_p**2 / max(abs(z0), 1e-6)) * meta.base_mva
        s_sc_f = (v_p**2 / max(abs(zf), 1e-6)) * meta.base_mva

        if scr_override is not None and p == meta.study_poi_bus_idx:
            s_sc_f = scr_override * s_r_p
            zf = ((v_p**2) * meta.base_mva / max(s_sc_f, 1e-6)) * (zf / max(abs(zf), 1e-6))

        z_th_pu[p] = zf
        afl_mva[p] = float(s_sc_f)
        afl_gva[p] = float(s_sc_f / 1000.0)
        scr[p] = float(s_sc_f / max(s_r_p, 1e-6))

        afl_no_syncon_mva[p] = float(s_sc_0)
        scr_no_syncon[p] = float(s_sc_0 / max(s_r_p, 1e-6))

        # Eq. (30) / (68) additive approximation
        if meta.syncon_bus_idx is not None and syncon_ssc_mva > 0.0:
            k_pc = float(abs(z_bus_base[p, meta.syncon_bus_idx]) / max(abs(z0), 1e-6))
            k_pc = float(np.clip(k_pc, 0.0, 1.0))
        else:
            k_pc = 0.0
        kappa_pc[p] = k_pc
        s_sc_add = s_sc_0 + k_pc * syncon_ssc_mva + meta.gfm_fault_support_mva
        scr_eff_additive[p] = float(s_sc_add / max(s_r_p, 1e-6))

    # Weighted SCR (WSCR) with electrical multi-infeed interaction factors
    wscr_weight = float(load_system_config()["network"]["wscr_coupling_weight"])
    ibr_buses = [b for b, s in meta.ibr_bus_s_mva.items() if s > 1e-6]
    wscr: dict[int, float] = {}
    for p in all_pois:
        s_r_p = meta.ibr_bus_s_mva.get(p, 800.0)
        z_pp = max(abs(z_bus_full[p, p]), 1e-6)
        coupled_s_r = s_r_p
        for q in ibr_buses:
            if q == p:
                continue
            m_pq = float(np.clip(abs(z_bus_full[p, q]) / z_pp, 0.0, 1.0))
            coupled_s_r += m_pq * meta.ibr_bus_s_mva[q] * wscr_weight
        wscr[p] = float(afl_mva[p] / max(coupled_s_r, 1e-6))

    return ShortCircuitResult(
        z_bus_sc_pu=z_bus_full,
        z_th_pu=z_th_pu,
        afl_mva=afl_mva,
        afl_gva=afl_gva,
        scr=scr,
        wscr=wscr,
        afl_no_syncon_mva=afl_no_syncon_mva,
        scr_no_syncon=scr_no_syncon,
        scr_eff_additive=scr_eff_additive,
        syncon_ssc_mva=float(syncon_ssc_mva),
        kappa_pc=kappa_pc,
    )


def cross_check_iec60909(net: pp.pandapowerNet, meta: NetworkMeta, bus_idx: int) -> float:
    """Cross-check AFL (MVA) using pandapower's IEC 60909 short-circuit module."""
    sc_net = copy.deepcopy(net)
    # Assign IEC 60909 parameters required by pandapower
    sc_net.ext_grid["s_sc_max_mva"] = meta.online_sg_ratings_mva.get(int(sc_net.ext_grid["bus"].iloc[0]), 800.0) / meta.sg_xdpp_pu
    sc_net.ext_grid["rx_max"] = meta.sg_ra_pu / meta.sg_xdpp_pu
    if len(sc_net.gen) > 0:
        is_sec_ibr = sc_net.gen["name"].astype(str).str.contains("IBR_Sec")
        sc_net.gen = sc_net.gen.loc[(sc_net.gen["in_service"]) & (~is_sec_ibr)].copy()
        if len(sc_net.gen) > 0:
            sn_arr = [
                meta.online_sg_ratings_mva.get(int(b), 600.0)
                for b in sc_net.gen["bus"].to_numpy()
            ]
            sc_net.gen["sn_mva"] = sn_arr
            sc_net.gen["vn_kv"] = sc_net.bus.loc[sc_net.gen["bus"], "vn_kv"].to_numpy()
            sc_net.gen["xdss_pu"] = meta.sg_xdpp_pu
            sc_net.gen["rdss_ohm"] = 0.0
            sc_net.gen["cos_phi"] = 0.85

    if len(sc_net.sgen) > 0:
        # Convert SynCon to generator for IEC 60909 subtransient contribution;
        # drop passive converter sgens (k=0) for classical passive fault-level screening
        syn_mask = sc_net.sgen["name"].astype(str).str.contains("SynCon")
        if syn_mask.any():
            syn_rows = sc_net.sgen.loc[syn_mask]
            for _, row in syn_rows.iterrows():
                pp.create_gen(
                    sc_net,
                    bus=int(row["bus"]),
                    p_mw=0.0,
                    vm_pu=1.0,
                    sn_mva=float(row["sn_mva"]),
                    vn_kv=float(sc_net.bus.at[int(row["bus"]), "vn_kv"]),
                    xdss_pu=meta.syncon_xdpp_pu,
                    rdss_ohm=0.0,
                    cos_phi=0.85,
                    name="SynCon_SC",
                )
        sc_net.sgen["in_service"] = False
        sc_net.sgen["k"] = 0.0

    sc.calc_sc(sc_net, bus=bus_idx, case="max", ip=False, ith=False, branch_results=False)
    skss_mw = float(sc_net.res_bus_sc.at[bus_idx, "skss_mw"])
    return skss_mw
