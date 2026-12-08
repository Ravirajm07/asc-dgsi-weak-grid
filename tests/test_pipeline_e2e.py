"""End-to-end verification tests for evaluation tables, figures, ablation, and reporting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.calibration.report import generate_report
from src.config_loader import ROOT_DIR
from src.evaluation.ablation import run_ablation_study
from src.evaluation.case_studies import run_cases_c1_to_c6
from src.evaluation.figures import generate_all_figures
from src.evaluation.metrics import evaluate_all_methods
from src.evaluation.tables import build_all_tables


def test_weights_and_ablation_invariants() -> None:
    parquet_path = ROOT_DIR / "data" / "processed" / "scenarios.parquet"
    df = pd.read_parquet(parquet_path)

    eval_out = evaluate_all_methods(df)
    for key in ("weights_fitted", "weights_equal", "weights_entropy"):
        w = np.asarray(eval_out[key], dtype=float)
        assert w.shape == (8,)
        assert np.all(w >= 0.0)
        assert abs(float(np.sum(w)) - 1.0) < 1e-6

    assert 0.0 <= eval_out["equal_weight_accuracy_pct"] <= 100.0
    assert 0.0 <= eval_out["entropy_weight_accuracy_pct"] <= 100.0

    ablation = run_ablation_study(eval_out["enriched_df"], weights=eval_out["weights_fitted"])
    assert len(ablation) == 9
    assert ablation[0]["removed_layer"] == "None"
    for row in ablation[1:]:
        assert abs(row["renormalized_weights_sum"] - 1.0) < 1e-6


def test_c1_to_c6_ordering_and_tables_figures_report() -> None:
    c1_c6 = run_cases_c1_to_c6(include_time_domain=False)
    assert set(c1_c6.keys()) == {"C1", "C2", "C3", "C4", "C5", "C6"}

    # Degradation C1 -> C4 and recovery C4 -> C5 -> C6
    assert c1_c6["C1"].asc_dgsi > c1_c6["C2"].asc_dgsi > c1_c6["C3"].asc_dgsi > c1_c6["C4"].asc_dgsi
    assert c1_c6["C5"].asc_dgsi > c1_c6["C4"].asc_dgsi
    assert c1_c6["C6"].asc_dgsi > c1_c6["C5"].asc_dgsi

    tables = build_all_tables(n_mc=10, save=True)
    for k in ("table7", "table8", "table9", "table10", "table11", "table12"):
        assert k in tables and len(tables[k]) > 0
    assert len(tables["table11"]["sweeps"]) > 0 and len(tables["table11"]["uncertainties"]) > 0

    figs = generate_all_figures()
    assert len(figs) == 10
    for f in figs:
        assert f.exists()

    report_path = generate_report(tables=tables)
    assert report_path.exists()
