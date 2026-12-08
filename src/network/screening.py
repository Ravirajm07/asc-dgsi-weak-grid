"""Stage I weak-POI screening score Gamma_p and candidate set P_weak (Eqs. 53-54)."""

from __future__ import annotations

from dataclasses import dataclass

from src.config_loader import load_normalization_config, load_system_config
from src.network.ieee39 import NetworkMeta
from src.network.short_circuit import ShortCircuitResult


@dataclass
class ScreenedPOI:
    poi_name: str
    bus_idx: int
    afl_mva: float
    scr: float
    wscr: float
    z_th_pu: float
    gamma_p: float
    is_weak: bool


@dataclass
class ScreeningResult:
    pois: list[ScreenedPOI]
    weak_bus_indices: list[int]
    weak_poi_names: list[str]


def _sat01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else float(x))


def _norm_pos(x: float, x_min: float, x_max: float) -> float:
    return _sat01((x - x_min) / max(x_max - x_min, 1e-12))


def screen_pois(sc_res: ShortCircuitResult, meta: NetworkMeta) -> ScreeningResult:
    """Evaluate Stage I weak-grid score Gamma_p (Eq. 53) and select P_weak (Eq. 54)."""
    norm_cfg = load_normalization_config()
    sys_cfg = load_system_config()

    bounds = norm_cfg["bounds"]
    sw = norm_cfg["sub_weights"]["screening"]
    lim = sys_cfg["screening"]

    omega_a = float(sw["omega_A"])
    omega_s = float(sw["omega_S"])
    omega_z = float(sw["omega_Z"])

    scr_lim = float(lim["scr_lim"])
    afl_lim_mva = float(lim["afl_lim_mva"])
    gamma_lim = float(lim["gamma_lim"])

    screened: list[ScreenedPOI] = []
    for name, b_idx in meta.candidate_poi_indices.items():
        afl_gva = sc_res.afl_gva[b_idx]
        afl_mva = sc_res.afl_mva[b_idx]
        scr_val = sc_res.scr[b_idx]
        wscr_val = sc_res.wscr[b_idx]
        z_mag = abs(sc_res.z_th_pu[b_idx])

        # Eq. (53)
        n_afl = _norm_pos(afl_gva, bounds["afl_gva"]["min"], bounds["afl_gva"]["max"])
        n_scr = _norm_pos(scr_val, bounds["scr"]["min"], bounds["scr"]["max"])
        n_z = _norm_pos(z_mag, bounds["zth_pu"]["min"], bounds["zth_pu"]["max"])
        gamma_p = omega_a * (1.0 - n_afl) + omega_s * (1.0 - n_scr) + omega_z * n_z

        # Eq. (54)
        is_weak = (scr_val < scr_lim) or (afl_mva < afl_lim_mva) or (gamma_p > gamma_lim)
        screened.append(
            ScreenedPOI(
                poi_name=name,
                bus_idx=b_idx,
                afl_mva=afl_mva,
                scr=scr_val,
                wscr=wscr_val,
                z_th_pu=z_mag,
                gamma_p=float(gamma_p),
                is_weak=bool(is_weak),
            )
        )

    screened.sort(key=lambda item: item.gamma_p, reverse=True)
    weak_bus_indices = [s.bus_idx for s in screened if s.is_weak]
    weak_poi_names = [s.poi_name for s in screened if s.is_weak]

    return ScreeningResult(
        pois=screened,
        weak_bus_indices=weak_bus_indices,
        weak_poi_names=weak_poi_names,
    )
