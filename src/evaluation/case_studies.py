"""Cases C1-C6 (Tables 6-8), Table 9 SynCon/PLL/GFM study, and Table 11 sweeps/MC robustness."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.index.aggregator import get_weight_vector
from src.index.layers import get_effective_norm_config
from src.index.pipeline import AssessmentOutput, assess_scenario
from src.network import ScenarioConfig


def case_configs_c1_to_c6() -> list[tuple[str, ScenarioConfig]]:
    """Build Table 6 operating scenarios C1-C6."""
    return [
        ("C1", ScenarioConfig(ires_penetration_pct=25.0, control_mode="GFL", syncon_mvar=0.0, pll_bw_hz=20.0, delay_ms=25.0)),
        ("C2", ScenarioConfig(ires_penetration_pct=50.0, control_mode="GFL", syncon_mvar=0.0, pll_bw_hz=20.0, delay_ms=30.0)),
        ("C3", ScenarioConfig(ires_penetration_pct=75.0, control_mode="GFL", syncon_mvar=0.0, pll_bw_hz=20.0, delay_ms=35.0)),
        ("C4", ScenarioConfig(ires_penetration_pct=90.0, control_mode="GFL", syncon_mvar=0.0, pll_bw_hz=20.0, delay_ms=45.0)),
        ("C5", ScenarioConfig(ires_penetration_pct=90.0, control_mode="GFL", syncon_mvar=300.0, pll_bw_hz=20.0, delay_ms=40.0)),
        ("C6", ScenarioConfig(ires_penetration_pct=90.0, control_mode="GFM", syncon_mvar=300.0, pll_bw_hz=20.0, delay_ms=15.0)),
    ]


def run_cases_c1_to_c6(
    norm_cfg: dict | None = None,
    weights_fitted: np.ndarray | None = None,
    include_time_domain: bool = True,
) -> dict[str, AssessmentOutput]:
    """Run full ASC-DGSI assessment on C1-C6."""
    results: dict[str, AssessmentOutput] = {}
    for name, cfg in case_configs_c1_to_c6():
        results[name] = assess_scenario(
            cfg,
            weight_scheme="fitted",
            custom_weights=weights_fitted,
            custom_norm_cfg=norm_cfg,
            include_time_domain=include_time_domain,
        )
    return results


def run_table9_study(
    norm_cfg: dict | None = None,
    weights_fitted: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Run Table 9 SynCon sizing (0/100/200/300 Mvar), 12 Hz PLL, and GFM study at 90% IRES."""
    specs = [
        ("0 Mvar SynCon, GFL", 0.0, "GFL", 20.0, 45.0),
        ("100 Mvar SynCon, GFL", 100.0, "GFL", 20.0, 42.0),
        ("200 Mvar SynCon, GFL", 200.0, "GFL", 20.0, 40.0),
        ("300 Mvar SynCon, GFL", 300.0, "GFL", 20.0, 40.0),
        ("300 Mvar SynCon, GFL (12 Hz)", 300.0, "GFL", 12.0, 40.0),
        ("300 Mvar SynCon, GFM", 300.0, "GFM", 20.0, 15.0),
    ]
    rows: list[dict[str, Any]] = []
    for label, sc_mvar, mode, pll_hz, delay_ms in specs:
        cfg = ScenarioConfig(
            ires_penetration_pct=90.0,
            control_mode=mode,  # type: ignore[arg-type]
            syncon_mvar=sc_mvar,
            pll_bw_hz=pll_hz,
            delay_ms=delay_ms,
        )
        out = assess_scenario(cfg, weight_scheme="fitted", custom_weights=weights_fitted, custom_norm_cfg=norm_cfg)
        rows.append(
            {
                "label": label,
                "syncon_mvar": sc_mvar,
                "mode": mode,
                "pll_hz": None if mode == "GFM" else pll_hz,
                "scr_eff": out.raw_inputs.scr,
                "zeta_min": out.raw_inputs.zeta_min,
                "eta_imp": out.raw_inputs.eta_imp,
                "v_pu": out.raw_inputs.v_pu,
                "asc_dgsi": out.asc_dgsi,
                "class_name": out.class_name,
            }
        )
    return rows


def run_table11_sweeps_and_mc(
    norm_cfg: dict | None = None,
    weights_fitted: np.ndarray | None = None,
    n_mc: int = 120,
    seed: int = 42,
) -> dict[str, Any]:
    """Run deterministic 1D parameter sweeps and Monte-Carlo robustness checks (Table 11)."""
    cfg_norm = norm_cfg or get_effective_norm_config()
    w = get_weight_vector("fitted", weights_fitted)

    def _score(c: ScenarioConfig) -> tuple[float, str]:
        out = assess_scenario(c, custom_weights=w, custom_norm_cfg=cfg_norm)
        return out.asc_dgsi, out.class_name

    # Deterministic sweeps across Table 11 variation ranges
    scr_vals = [_score(ScenarioConfig(ires_penetration_pct=75.0, scr_override=s))[0] for s in [1.5, 3.0, 5.0, 7.5]]
    pen_vals = [_score(ScenarioConfig(ires_penetration_pct=p))[0] for p in [25.0, 50.0, 75.0, 90.0]]
    pll_vals = [_score(ScenarioConfig(ires_penetration_pct=75.0, pll_bw_hz=f))[0] for f in [5.0, 12.0, 18.0, 25.0]]
    syn_vals = [_score(ScenarioConfig(ires_penetration_pct=90.0, syncon_mvar=m))[0] for m in [0.0, 100.0, 200.0, 350.0]]
    del_vals = [_score(ScenarioConfig(ires_penetration_pct=65.0, delay_ms=d))[0] for d in [10.0, 50.0, 100.0, 150.0]]
    gfm_vals = [
        _score(ScenarioConfig(ires_penetration_pct=90.0, control_mode="GFM", syncon_mvar=200.0, gfm_virtual_damping_pu=d))[0]
        for d in [0.1, 0.4, 0.8, 1.2]
    ]

    sweeps = {
        "SCR": {"range": [1.5, 7.5], "computed_range": [float(min(scr_vals)), float(max(scr_vals))]},
        "IRES penetration": {"range": [25.0, 90.0], "computed_range": [float(pen_vals[0]), float(pen_vals[-1])]},
        "PLL bandwidth": {"range": [5.0, 25.0], "computed_range": [float(pll_vals[0]), float(pll_vals[-1])]},
        "SynCon size": {"range": [0.0, 350.0], "computed_range": [float(syn_vals[0]), float(syn_vals[-1])]},
        "Cyber/control delay": {"range": [10.0, 150.0], "computed_range": [float(del_vals[0]), float(del_vals[-1])]},
        "GFM virtual damping": {"range": [0.1, 1.2], "computed_range": [float(gfm_vals[0]), float(gfm_vals[-1])]},
    }

    # Monte-Carlo uncertainty robustness around representative nominal operating points
    rng = np.random.default_rng(seed)
    n_pts = max(20, n_mc // 5)
    bases = [
        ScenarioConfig(ires_penetration_pct=30.0, control_mode="GFL", syncon_mvar=0.0),
        ScenarioConfig(ires_penetration_pct=55.0, control_mode="GFL", syncon_mvar=0.0),
        ScenarioConfig(ires_penetration_pct=85.0, control_mode="GFM", syncon_mvar=250.0),
    ]
    base_classes = [_score(b)[1] for b in bases]

    def _mc_source(sampler) -> dict[str, float]:
        diffs: list[float] = []
        same_cls: list[bool] = []
        for b_cfg in bases:
            b_score, b_cls = _score(b_cfg)
            for _ in range(n_pts):
                c_pert = sampler(b_cfg)
                p_score, p_cls = _score(c_pert)
                diffs.append(p_score - b_score)
                same_cls.append(p_cls == b_cls)
        return {
            "pm": float(np.std(diffs, ddof=1)),
            "stable_pct": float(np.mean(same_cls) * 100.0),
        }

    uncertainties = {
        "Load demand": _mc_source(
            lambda b: ScenarioConfig(**{**b.__dict__, "load_scale": float(rng.uniform(0.85, 1.15))})
        ),
        "IRES output": _mc_source(
            lambda b: ScenarioConfig(**{**b.__dict__, "ibr_output_scale": float(rng.uniform(0.80, 1.20))})
        ),
        "Line impedance": _mc_source(
            lambda b: ScenarioConfig(**{**b.__dict__, "line_impedance_scale": float(rng.uniform(0.90, 1.09))})
        ),
        "PLL bandwidth": _mc_source(
            lambda b: ScenarioConfig(**{**b.__dict__, "pll_bw_hz": float(rng.uniform(8.0, 25.0))})
        ),
        "Cyber delay": _mc_source(
            lambda b: ScenarioConfig(**{**b.__dict__, "delay_ms": float(rng.uniform(10.0, 150.0))})
        ),
    }
    _ = base_classes

    return {"sweeps": sweeps, "uncertainties": uncertainties}


def main() -> None:
    res = run_cases_c1_to_c6(include_time_domain=False)
    for k, out in res.items():
        print(f"{k}: score={out.asc_dgsi:.3f} eq={out.asc_dgsi_equal:.3f} class={out.class_name} weak={out.action.weakest_layer}")


if __name__ == "__main__":
    main()
