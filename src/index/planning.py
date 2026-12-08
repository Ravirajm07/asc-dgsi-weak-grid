"""Planning optimization max ASC-DGSI - lambda_C * C_sup (Eq. 49)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from src.network.ieee39 import ScenarioConfig


@dataclass
class PlanningCandidate:
    syncon_mvar: float
    control_mode: str
    pll_bw_hz: float
    curtailment_pct: float
    asc_dgsi: float
    class_name: str
    cost_normalized: float
    objective: float
    scr_eff: float
    zeta_min: float
    eta_imp: float


@dataclass
class PlanningResult:
    baseline: PlanningCandidate
    recommended: PlanningCandidate
    candidates: list[PlanningCandidate]


def _support_cost_normalized(
    syncon_mvar: float,
    mode: str,
    pll_bw_hz: float,
    curtailment_pct: float,
) -> float:
    """Normalized capital/operational support cost C_sup in [0, 1+]."""
    c_syncon = syncon_mvar / 350.0
    c_gfm = 0.25 if mode == "GFM" else (0.12 if mode == "HYB" else 0.0)
    c_pll = max(0.0, (20.0 - pll_bw_hz) / 15.0) * 0.05
    c_curt = (curtailment_pct / 25.0) * 0.60
    return float(c_syncon + c_gfm + c_pll + c_curt)


def optimize_support(
    base_cfg: ScenarioConfig,
    assess_fn: Callable[[ScenarioConfig], dict],
    lambda_c: float = 0.20,
) -> PlanningResult:
    """Solve planning extension (Eq. 49) over SynCon sizing, GFM/HYB mode, PLL retuning, and curtailment."""
    base_out = assess_fn(base_cfg)
    baseline = PlanningCandidate(
        syncon_mvar=base_cfg.syncon_mvar,
        control_mode=base_cfg.control_mode,
        pll_bw_hz=base_cfg.pll_bw_hz,
        curtailment_pct=0.0,
        asc_dgsi=float(base_out["asc_dgsi"]),
        class_name=str(base_out["class_name"]),
        cost_normalized=0.0,
        objective=float(base_out["asc_dgsi"]),
        scr_eff=float(base_out["scr_eff"]),
        zeta_min=float(base_out["zeta_min"]),
        eta_imp=float(base_out["eta_imp"]),
    )

    grid_specs = [
        (0.0, "GFL", 20.0, 0.0),
        (100.0, "GFL", 20.0, 0.0),
        (200.0, "GFL", 20.0, 0.0),
        (300.0, "GFL", 20.0, 0.0),
        (300.0, "GFL", 12.0, 0.0),
        (200.0, "HYB", 14.0, 0.0),
        (300.0, "GFM", 12.0, 0.0),
        (350.0, "GFM", 12.0, 0.0),
        (200.0, "GFM", 12.0, 10.0),
    ]

    candidates: list[PlanningCandidate] = []
    for sc_mvar, mode, pll_hz, curt_pct in grid_specs:
        cand_cfg = ScenarioConfig(
            ires_penetration_pct=max(25.0, base_cfg.ires_penetration_pct - curt_pct),
            load_scale=base_cfg.load_scale,
            line_impedance_scale=base_cfg.line_impedance_scale,
            ibr_output_scale=base_cfg.ibr_output_scale * (1.0 - curt_pct / 100.0),
            control_mode=mode,  # type: ignore[arg-type]
            pll_bw_hz=pll_hz,
            delay_ms=15.0 if mode == "GFM" else base_cfg.delay_ms,
            gfm_virtual_damping_pu=base_cfg.gfm_virtual_damping_pu,
            syncon_mvar=sc_mvar,
            syncon_avr_pss=base_cfg.syncon_avr_pss,
        )
        out = assess_fn(cand_cfg)
        c_sup = _support_cost_normalized(sc_mvar, mode, pll_hz, curt_pct)
        obj = float(out["asc_dgsi"]) - lambda_c * c_sup
        candidates.append(
            PlanningCandidate(
                syncon_mvar=sc_mvar,
                control_mode=mode,
                pll_bw_hz=pll_hz,
                curtailment_pct=curt_pct,
                asc_dgsi=float(out["asc_dgsi"]),
                class_name=str(out["class_name"]),
                cost_normalized=c_sup,
                objective=obj,
                scr_eff=float(out["scr_eff"]),
                zeta_min=float(out["zeta_min"]),
                eta_imp=float(out["eta_imp"]),
            )
        )

    best = max(candidates, key=lambda c: c.objective)
    return PlanningResult(baseline=baseline, recommended=best, candidates=candidates)
