"""Eight multidomain normalized stability layers (Eqs. 9, 12, 16, 22, 24, 28, 32-35, 55-74)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config_loader import load_calibrated_config, load_normalization_config
from src.index.normalization import normalize_benefit, normalize_cost, sat


@dataclass
class RawLayerInputs:
    afl_gva: float
    scr: float
    wscr: float
    v_pu: float
    vsf: float
    vlr: float
    zeta_min: float
    h2_norm: float
    eta_imp: float
    delta_scr: float
    delta_zeta: float
    delta_eta: float
    delta_qsc_pu: float
    syncon_mvar: float
    pll_bw_hz: float
    f_nom_hz: float
    delay_ms: float
    delay_max_ms: float
    control_mode: str
    dq_misalign_rad: float
    rho_local: float
    is_small_signal_stable: bool = True


@dataclass
class LayerScores:
    AFLI: float
    VSI: float
    DSI: float
    HSI: float
    ISI: float
    SCI: float
    CSI: float
    RPI: float

    def as_array(self) -> np.ndarray:
        return np.array(
            [self.AFLI, self.VSI, self.DSI, self.HSI, self.ISI, self.SCI, self.CSI, self.RPI],
            dtype=float,
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "AFLI": self.AFLI,
            "VSI": self.VSI,
            "DSI": self.DSI,
            "HSI": self.HSI,
            "ISI": self.ISI,
            "SCI": self.SCI,
            "CSI": self.CSI,
            "RPI": self.RPI,
        }


def get_effective_norm_config() -> dict:
    """Return normalization config merged with frozen calibrated bounds/sub-weights if present."""
    base = load_normalization_config()
    cal = load_calibrated_config()
    if not cal:
        return base
    merged = {
        "bounds": {k: dict(v) for k, v in base["bounds"].items()},
        "sub_weights": {k: dict(v) for k, v in base["sub_weights"].items()},
        "voltage_limits": dict(base["voltage_limits"]),
        "security_gates": dict(base["security_gates"]),
        "layer_weights": dict(base["layer_weights"]),
        "classification": dict(base["classification"]),
    }
    if "bounds" in cal:
        for k, v in cal["bounds"].items():
            if k in merged["bounds"]:
                merged["bounds"][k] = dict(v)
    if "sub_weights" in cal:
        for k, v in cal["sub_weights"].items():
            if k in merged["sub_weights"]:
                merged["sub_weights"][k] = dict(v)
    if "layer_weights" in cal:
        merged["layer_weights"]["fitted"] = list(cal["layer_weights"])
    return merged


def compute_afli(afl_gva: float, scr: float, norm_cfg: dict | None = None) -> float:
    cfg = norm_cfg or get_effective_norm_config()
    b = cfg["bounds"]
    sw = cfg["sub_weights"]["afli"]
    a_a = float(sw["alpha_A"])
    a_s = float(sw["alpha_S"])
    val = a_a * float(normalize_benefit(afl_gva, b["afl_gva"]["min"], b["afl_gva"]["max"])) + a_s * float(
        normalize_benefit(scr, b["scr"]["min"], b["scr"]["max"])
    )
    return float(sat(val))


def compute_vsi(vsf: float, vlr: float, norm_cfg: dict | None = None) -> float:
    cfg = norm_cfg or get_effective_norm_config()
    b = cfg["bounds"]
    sw = cfg["sub_weights"]["vsi"]
    b1 = float(sw["beta_1"])
    b2 = float(sw["beta_2"])
    val = b1 * float(normalize_cost(vsf, b["vsf"]["min"], b["vsf"]["max"])) + b2 * float(
        normalize_cost(vlr, b["vlr"]["min"], b["vlr"]["max"])
    )
    return float(sat(val))


def compute_dsi(zeta_min: float, is_stable: bool = True, norm_cfg: dict | None = None) -> float:
    if not is_stable or zeta_min <= 0.0:
        return 0.0
    cfg = norm_cfg or get_effective_norm_config()
    b = cfg["bounds"]["zeta_min"]
    return float(normalize_benefit(zeta_min, b["min"], b["max"]))


def compute_hsi(h2_norm: float, is_stable: bool = True, norm_cfg: dict | None = None) -> float:
    if not is_stable or not np.isfinite(h2_norm):
        return 0.0
    cfg = norm_cfg or get_effective_norm_config()
    b = cfg["bounds"]["h2_norm"]
    return float(normalize_cost(h2_norm, b["min"], b["max"]))


def compute_isi(eta_imp: float, norm_cfg: dict | None = None) -> float:
    cfg = norm_cfg or get_effective_norm_config()
    b = cfg["bounds"]["eta_imp"]
    return float(normalize_benefit(eta_imp, b["min"], b["max"]))


def compute_sci(
    syncon_mvar: float,
    delta_scr: float,
    delta_zeta: float,
    delta_eta: float,
    delta_qsc_pu: float,
    norm_cfg: dict | None = None,
) -> float:
    """Compute SynCon support index SCI_p (Eqs. 32, 69). Zero identically when no SynCon."""
    if syncon_mvar <= 0.0:
        return 0.0
    cfg = norm_cfg or get_effective_norm_config()
    b = cfg["bounds"]
    sw = cfg["sub_weights"]["sci"]
    val = (
        float(sw["gamma_1"]) * float(normalize_benefit(max(0.0, delta_scr), b["delta_scr"]["min"], b["delta_scr"]["max"]))
        + float(sw["gamma_2"]) * float(normalize_benefit(max(0.0, delta_zeta), b["delta_zeta"]["min"], b["delta_zeta"]["max"]))
        + float(sw["gamma_3"]) * float(normalize_benefit(max(0.0, delta_eta), b["delta_eta"]["min"], b["delta_eta"]["max"]))
        + float(sw["gamma_4"]) * float(normalize_benefit(max(0.0, delta_qsc_pu), b["delta_qsc"]["min"], b["delta_qsc"]["max"]))
    )
    return float(sat(val))


def compute_csi(
    pll_bw_hz: float,
    f_nom_hz: float,
    delay_ms: float,
    delay_max_ms: float,
    control_mode: str,
    dq_misalign_rad: float,
    norm_cfg: dict | None = None,
) -> float:
    """Compute cyber-physical converter-control strength index CSI_p (Eqs. 33-35, 71-73)."""
    cfg = norm_cfg or get_effective_norm_config()
    b = cfg["bounds"]
    sw = cfg["sub_weights"]["csi"]
    cm_scores = cfg["sub_weights"]["control_mode_scores"]

    # For pure GFM mode, PLL is not used; virtual frequency tracking is low-bandwidth
    pll_ratio = (pll_bw_hz / max(f_nom_hz, 1.0)) if control_mode != "GFM" else float(b["pll_ratio"]["min"])
    psi_pll = float(normalize_cost(pll_ratio, b["pll_ratio"]["min"], b["pll_ratio"]["max"]))
    psi_tau = float(normalize_cost(delay_ms / max(delay_max_ms, 1.0), b["delay_ratio"]["min"], b["delay_ratio"]["max"]))
    psi_cm = float(cm_scores.get(control_mode, cm_scores["GFL"]))
    psi_dq = float(normalize_cost(abs(dq_misalign_rad), b["dq_misalign_rad"]["min"], b["dq_misalign_rad"]["max"]))

    val = (
        float(sw["chi_1"]) * psi_pll
        + float(sw["chi_2"]) * psi_tau
        + float(sw["chi_3"]) * psi_cm
        + float(sw["chi_4"]) * psi_dq
    )
    return float(sat(val))


def compute_rpi(rho_local: float, norm_cfg: dict | None = None) -> float:
    """Compute renewable penetration index RPI_p (Eqs. 9, 74)."""
    cfg = norm_cfg or get_effective_norm_config()
    b = cfg["bounds"]["rho_local"]
    return float(1.0 - normalize_benefit(rho_local, b["min"], b["max"]))


def compute_all_layers(raw: RawLayerInputs, norm_cfg: dict | None = None) -> LayerScores:
    cfg = norm_cfg or get_effective_norm_config()
    return LayerScores(
        AFLI=compute_afli(raw.afl_gva, raw.scr, cfg),
        VSI=compute_vsi(raw.vsf, raw.vlr, cfg),
        DSI=compute_dsi(raw.zeta_min, raw.is_small_signal_stable, cfg),
        HSI=compute_hsi(raw.h2_norm, raw.is_small_signal_stable, cfg),
        ISI=compute_isi(raw.eta_imp, cfg),
        SCI=compute_sci(raw.syncon_mvar, raw.delta_scr, raw.delta_zeta, raw.delta_eta, raw.delta_qsc_pu, cfg),
        CSI=compute_csi(
            raw.pll_bw_hz,
            raw.f_nom_hz,
            raw.delay_ms,
            raw.delay_max_ms,
            raw.control_mode,
            raw.dq_misalign_rad,
            cfg,
        ),
        RPI=compute_rpi(raw.rho_local, cfg),
    )
