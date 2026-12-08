"""Generate computed Tables 7-12 alongside Paper (reported) targets."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.config_loader import ROOT_DIR, load_paper_targets
from src.evaluation.ablation import run_ablation_study
from src.evaluation.case_studies import (
    run_cases_c1_to_c6,
    run_table9_study,
    run_table11_sweeps_and_mc,
)
from src.evaluation.metrics import evaluate_all_methods
from src.index.layers import get_effective_norm_config

TABLES_DIR = ROOT_DIR / "reports" / "tables"


def _pct_diff(computed: float | None, reported: float | None) -> float | None:
    if computed is None or reported is None or abs(reported) < 1e-12:
        return None
    return float((computed - reported) / abs(reported) * 100.0)


def build_all_tables(
    scenarios_df: pd.DataFrame | None = None,
    n_mc: int = 50,
    save: bool = True,
) -> dict[str, Any]:
    """Compute Tables 7-12 from the physics models and pair with paper targets."""
    targets = load_paper_targets()
    norm_cfg = get_effective_norm_config()

    if scenarios_df is None:
        parquet_path = ROOT_DIR / "data" / "processed" / "scenarios.parquet"
        scenarios_df = pd.read_parquet(parquet_path)

    eval_out = evaluate_all_methods(scenarios_df, norm_cfg=norm_cfg)
    w_fitted = np.asarray(eval_out["weights_fitted"], dtype=float)

    c1_c6 = run_cases_c1_to_c6(norm_cfg=norm_cfg, weights_fitted=w_fitted, include_time_domain=True)
    t9_rows = run_table9_study(norm_cfg=norm_cfg, weights_fitted=w_fitted)
    t11_res = run_table11_sweeps_and_mc(norm_cfg=norm_cfg, weights_fitted=w_fitted, n_mc=n_mc)
    t12_rows = run_ablation_study(eval_out["enriched_df"], weights=w_fitted, norm_cfg=norm_cfg)

    # Table 7
    table7: list[dict[str, Any]] = []
    for case_name, out in c1_c6.items():
        rep = targets["table7"][case_name]
        table7.append(
            {
                "case": case_name,
                "afl_gva": {"computed": out.raw_inputs.afl_gva, "reported": rep["afl_gva"], "pct_diff": _pct_diff(out.raw_inputs.afl_gva, rep["afl_gva"])},
                "scr": {"computed": out.raw_inputs.scr, "reported": rep["scr"], "pct_diff": _pct_diff(out.raw_inputs.scr, rep["scr"])},
                "v_pu": {"computed": out.raw_inputs.v_pu, "reported": rep["v_pu"], "pct_diff": _pct_diff(out.raw_inputs.v_pu, rep["v_pu"])},
                "vsf": {"computed": out.raw_inputs.vsf, "reported": rep["vsf"], "pct_diff": _pct_diff(out.raw_inputs.vsf, rep["vsf"])},
                "zeta_min": {"computed": out.raw_inputs.zeta_min, "reported": rep["zeta_min"], "pct_diff": _pct_diff(out.raw_inputs.zeta_min, rep["zeta_min"])},
                "h2_norm": {"computed": out.raw_inputs.h2_norm, "reported": rep["h2_norm"], "pct_diff": _pct_diff(out.raw_inputs.h2_norm, rep["h2_norm"])},
                "eta_imp": {"computed": out.raw_inputs.eta_imp, "reported": rep["eta_imp"], "pct_diff": _pct_diff(out.raw_inputs.eta_imp, rep["eta_imp"])},
                "AFLI": {"computed": out.layers.AFLI, "reported": rep["AFLI"]},
                "VSI": {"computed": out.layers.VSI, "reported": rep["VSI"]},
                "DSI": {"computed": out.layers.DSI, "reported": rep["DSI"]},
                "HSI": {"computed": out.layers.HSI, "reported": rep["HSI"]},
                "ISI": {"computed": out.layers.ISI, "reported": rep["ISI"]},
            }
        )

    # Table 8
    table8: list[dict[str, Any]] = []
    for case_name, out in c1_c6.items():
        rep = targets["table8"][case_name]
        table8.append(
            {
                "case": case_name,
                "layers_computed": out.layers.as_dict(),
                "layers_reported": {k: rep[k] for k in ("AFLI", "VSI", "DSI", "HSI", "ISI", "SCI", "CSI", "RPI")},
                "computed_fitted": out.asc_dgsi,
                "computed_equal": out.asc_dgsi_equal,
                "computed_entropy": out.asc_dgsi_entropy,
                "reported_score": rep["reported_score"],
                "reported_equal": rep["equal_mean"],
                "class_computed": out.class_name,
                "class_reported": rep["class"],
                "weakest_layer": out.action.weakest_layer,
            }
        )

    # Table 9
    table9: list[dict[str, Any]] = []
    for comp, rep in zip(t9_rows, targets["table9"], strict=True):
        table9.append(
            {
                "label": comp["label"],
                "scr_eff": {"computed": comp["scr_eff"], "reported": rep["scr_eff"], "pct_diff": _pct_diff(comp["scr_eff"], rep["scr_eff"])},
                "zeta_min": {"computed": comp["zeta_min"], "reported": rep["zeta_min"], "pct_diff": _pct_diff(comp["zeta_min"], rep["zeta_min"])},
                "eta_imp": {"computed": comp["eta_imp"], "reported": rep["eta_imp"], "pct_diff": _pct_diff(comp["eta_imp"], rep["eta_imp"])},
                "v_pu": {
                    "computed": comp["v_pu"],
                    "reported": rep["v_pu"],
                    "note": "computed here, not reported in the paper" if rep["v_pu"] is None else "",
                },
                "asc_dgsi": {"computed": comp["asc_dgsi"], "reported": rep["asc_dgsi"], "pct_diff": _pct_diff(comp["asc_dgsi"], rep["asc_dgsi"])},
            }
        )

    # Table 10
    table10: list[dict[str, Any]] = []
    for item in eval_out["results"]:
        rep = targets["table10"][item.method]
        table10.append(
            {
                "method": item.method,
                "accuracy_computed": item.accuracy_pct,
                "heldout_accuracy_computed": item.heldout_accuracy_pct,
                "accuracy_reported": rep["accuracy"],
                "misclass_computed": item.misclass_pct,
                "std_computed": item.std_pct,
                "std_reported": rep["std"],
                "ci_computed": [item.ci_low, item.ci_high],
                "ci_reported": [rep["ci_low"], rep["ci_high"]],
                "runtime_computed": item.runtime_s,
                "runtime_reported": rep["runtime_s"],
                "rank_computed": item.rank,
                "rank_reported": rep["rank"],
                "wilcoxon_p_vs_asc": item.wilcoxon_p_vs_asc,
                "per_class": item.per_class,
                "confusion": item.confusion,
            }
        )
    # Full EMT timing reference row
    rep_emt = targets["table10"]["Full EMT screening"]
    table10.append(
        {
            "method": "Full EMT screening",
            "accuracy_computed": None,
            "heldout_accuracy_computed": None,
            "accuracy_reported": None,
            "misclass_computed": None,
            "std_computed": None,
            "std_reported": None,
            "ci_computed": None,
            "ci_reported": None,
            "runtime_computed": eval_out["emt_runtime_s"],
            "runtime_reported": rep_emt["runtime_s"],
            "rank_computed": None,
            "rank_reported": None,
            "wilcoxon_p_vs_asc": None,
            "per_class": None,
            "confusion": None,
        }
    )

    # Table 11
    table11 = {
        "sweeps": {
            k: {
                "range": v["range"],
                "computed_range": v["computed_range"],
                "reported_range": targets["table11"]["sweeps"][k]["score_range"],
            }
            for k, v in t11_res["sweeps"].items()
        },
        "uncertainties": {
            k: {
                "variation": targets["table11"]["uncertainties"][k]["variation"],
                "pm_computed": v["pm"],
                "pm_reported": targets["table11"]["uncertainties"][k]["pm"],
                "stable_pct_computed": v["stable_pct"],
                "stable_pct_reported": targets["table11"]["uncertainties"][k]["stable_pct"],
            }
            for k, v in t11_res["uncertainties"].items()
        },
    }

    # Table 12
    table12: list[dict[str, Any]] = []
    for row in t12_rows:
        rep = targets["table12"][row["removed_layer"]]
        table12.append(
            {
                **row,
                "accuracy_reported": rep["accuracy"],
                "drop_pp_reported": rep["drop_pp"],
            }
        )

    payload = {
        "table7": table7,
        "table8": table8,
        "table9": table9,
        "table10": table10,
        "table11": table11,
        "table12": table12,
        "meta": {
            "n_scenarios": int(len(scenarios_df)),
            "weak_poi_fraction": eval_out["weak_poi_fraction"],
            "weights_equal": eval_out["weights_equal"],
            "weights_entropy": eval_out["weights_entropy"],
            "weights_fitted": eval_out["weights_fitted"],
            "equal_weight_accuracy_pct": eval_out["equal_weight_accuracy_pct"],
            "entropy_weight_accuracy_pct": eval_out["entropy_weight_accuracy_pct"],
        },
    }

    if save:
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        out_json = TABLES_DIR / "computed_tables.json"
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def main() -> None:
    build_all_tables(save=True)
    print(f"Saved computed Tables 7-12 -> {TABLES_DIR / 'computed_tables.json'}")


if __name__ == "__main__":
    main()
