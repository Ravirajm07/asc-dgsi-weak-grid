"""Independent mandatory operating and dynamic security gates (Eqs. 42-47, Section 2.5)."""

from __future__ import annotations

from dataclasses import dataclass

from src.config_loader import load_normalization_config


@dataclass
class SecurityGateStatus:
    voltage_ok: bool
    current_ok: bool
    eigenvalue_ok: bool
    nyquist_ok: bool
    scr_ok: bool
    delay_ok: bool
    all_passed: bool
    failed_checks: list[str]


def evaluate_security_gates(
    v_pu: float,
    i_conv_pu: float,
    is_small_signal_stable: bool,
    zeta_min: float,
    eta_imp: float,
    nyquist_passed: bool,
    scr_eff: float,
    delay_ms: float,
) -> SecurityGateStatus:
    """Evaluate mandatory security gates independently of numerical ASC-DGSI score."""
    sg = load_normalization_config()["security_gates"]

    v_ok = float(sg["v_min_pu"]) <= v_pu <= float(sg["v_max_pu"])
    i_ok = i_conv_pu <= float(sg["i_max_pu"])
    eig_ok = bool(is_small_signal_stable) and (zeta_min >= float(sg["zeta_min"]))
    nyq_ok = bool(nyquist_passed) and (eta_imp >= float(sg["eta_imp_min"]))
    scr_ok = scr_eff >= float(sg["scr_eff_min"])
    del_ok = 0.0 <= delay_ms <= float(sg["delay_max_ms"])

    failed: list[str] = []
    if not v_ok:
        failed.append(f"Voltage limit ({v_pu:.3f} pu outside [{sg['v_min_pu']}, {sg['v_max_pu']}])")
    if not i_ok:
        failed.append(f"Converter current limit ({i_conv_pu:.3f} > {sg['i_max_pu']} pu)")
    if not eig_ok:
        failed.append(f"Eigenvalue/damping check (stable={is_small_signal_stable}, zeta_min={zeta_min:.4f})")
    if not nyq_ok:
        failed.append(f"Nyquist/impedance check (nyquist={nyquist_passed}, eta_imp={eta_imp:.3f})")
    if not scr_ok:
        failed.append(f"Minimum SCR_eff check ({scr_eff:.2f} < {sg['scr_eff_min']})")
    if not del_ok:
        failed.append(f"Cyber delay bound ({delay_ms:.1f} > {sg['delay_max_ms']} ms)")

    return SecurityGateStatus(
        voltage_ok=v_ok,
        current_ok=i_ok,
        eigenvalue_ok=eig_ok,
        nyquist_ok=nyq_ok,
        scr_ok=scr_ok,
        delay_ok=del_ok,
        all_passed=(len(failed) == 0),
        failed_checks=failed,
    )
