"""Independent ground-truth stability labeling via nonlinear time-domain simulation.

INTEGRITY GUARANTEE: This module NEVER imports or reads ASC-DGSI or any of its 8 layers.
Labels come exclusively from physical waveform criteria in config/labels.yaml evaluated on
stiff nonlinear solve_ivp disturbance simulations.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from src.config_loader import load_labels_config
from src.dynamics.grid_dae import CoupledPOIModel
from src.dynamics.time_domain import TimeDomainResult, simulate_disturbance

CLASS_ORDER = ("Secure", "Acceptable", "Marginal", "Critical")


@dataclass
class IndependentLabelResult:
    label: str
    worst_max_v_dev_pu: float
    worst_v_min_pu: float
    worst_v_max_pu: float
    worst_settling_s: float
    worst_obs_damping: float
    worst_freq_dev_hz: float
    worst_rocof_hz_s: float
    worst_isat_s: float
    worst_pll_deg: float
    diverged: bool
    emt_runtime_s: float


def _check_tier(metrics: dict[str, float], tier_cfg: dict[str, float]) -> bool:
    return (
        metrics["max_v_dev_pu"] <= float(tier_cfg["max_v_dev_pu"])
        and metrics["v_min_pu"] >= float(tier_cfg["v_abs_min_pu"])
        and metrics["v_max_pu"] <= float(tier_cfg["v_abs_max_pu"])
        and metrics["settling_time_s"] <= float(tier_cfg["max_settling_s"])
        and metrics["obs_damping"] >= float(tier_cfg["min_obs_damping"])
        and metrics["max_freq_dev_hz"] <= float(tier_cfg["max_freq_dev_hz"])
        and metrics["max_rocof_hz_s"] <= float(tier_cfg["max_rocof_hz_s"])
        and metrics["i_sat_duration_s"] <= float(tier_cfg["max_isat_s"])
        and metrics["max_pll_angle_deg"] <= float(tier_cfg["max_pll_angle_deg"])
    )


def classify_time_domain_waveforms(results: list[TimeDomainResult]) -> tuple[str, dict[str, float], bool]:
    """Classify scenario from worst-case physical waveform metrics across disturbance set."""
    crit = load_labels_config()["criteria"]
    diverged = any(r.diverged for r in results)

    worst = {
        "max_v_dev_pu": max(r.max_v_dev_pu for r in results),
        "v_min_pu": min(r.v_min_pu for r in results),
        "v_max_pu": max(r.v_max_pu for r in results),
        "settling_time_s": max(r.settling_time_s for r in results),
        "obs_damping": min(r.obs_damping for r in results),
        "max_freq_dev_hz": max(r.max_freq_dev_hz for r in results),
        "max_rocof_hz_s": max(r.max_rocof_hz_s for r in results),
        "i_sat_duration_s": max(r.i_sat_duration_s for r in results),
        "max_pll_angle_deg": max(r.max_pll_angle_deg for r in results),
    }

    if diverged:
        return "Critical", worst, True
    if _check_tier(worst, crit["secure"]):
        return "Secure", worst, False
    if _check_tier(worst, crit["acceptable"]):
        return "Acceptable", worst, False
    if _check_tier(worst, crit["marginal"]):
        return "Marginal", worst, False
    return "Critical", worst, False


def label_scenario_independently(
    model: CoupledPOIModel,
    disturbances: tuple[str, ...] = ("ibr_step", "three_phase_fault", "load_step"),
) -> IndependentLabelResult:
    """Run full nonlinear time-domain simulations and return independent ground-truth label."""
    t0 = time.perf_counter()
    td_results = [simulate_disturbance(model, disturbance_type=d) for d in disturbances]
    elapsed = time.perf_counter() - t0

    label, worst, diverged = classify_time_domain_waveforms(td_results)
    return IndependentLabelResult(
        label=label,
        worst_max_v_dev_pu=worst["max_v_dev_pu"],
        worst_v_min_pu=worst["v_min_pu"],
        worst_v_max_pu=worst["v_max_pu"],
        worst_settling_s=worst["settling_time_s"],
        worst_obs_damping=worst["obs_damping"],
        worst_freq_dev_hz=worst["max_freq_dev_hz"],
        worst_rocof_hz_s=worst["max_rocof_hz_s"],
        worst_isat_s=worst["i_sat_duration_s"],
        worst_pll_deg=worst["max_pll_angle_deg"],
        diverged=diverged,
        emt_runtime_s=elapsed,
    )
