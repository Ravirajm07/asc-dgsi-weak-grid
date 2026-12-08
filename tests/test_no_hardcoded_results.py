"""Integrity test: ensure no reported value from paper_targets.yaml is hardcoded in src/."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
TARGETS_PATH = ROOT_DIR / "config" / "paper_targets.yaml"
SRC_DIR = ROOT_DIR / "src"
ALLOWED_READER = (SRC_DIR / "config_loader.py").resolve()

# Input-parameter keys in paper_targets.yaml that define scenario inputs rather than reported results
INPUT_METADATA_KEYS = {"syncon_mvar", "pll_hz", "range", "rank", "variation", "label", "class"}


def _collect_reported_floats(obj: Any, parent_key: str = "") -> set[float]:
    values: set[float] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in INPUT_METADATA_KEYS:
                continue
            values.update(_collect_reported_floats(v, str(k)))
    elif isinstance(obj, list):
        for item in obj:
            values.update(_collect_reported_floats(item, parent_key))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        val = float(obj)
        if val != 0.0:
            values.add(val)
    return values


def test_no_hardcoded_paper_results_in_src() -> None:
    with TARGETS_PATH.open("r", encoding="utf-8") as fh:
        targets = yaml.safe_load(fh)
    forbidden_floats = _collect_reported_floats(targets)
    assert len(forbidden_floats) > 50, "Expected full set of paper target floats"

    violations: list[str] = []
    for py_file in sorted(SRC_DIR.rglob("*.py")):
        if py_file.resolve() == ALLOWED_READER:
            continue
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                for target_val in forbidden_floats:
                    if abs(node.value - target_val) <= 1e-9:
                        violations.append(
                            f"{py_file.relative_to(ROOT_DIR)}:{node.lineno} contains literal {node.value} matching paper target {target_val}"
                        )
            # Also ensure paper_targets.yaml is never opened directly outside config_loader.py
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if "paper_targets.yaml" in node.value:
                    violations.append(
                        f"{py_file.relative_to(ROOT_DIR)}:{node.lineno} references 'paper_targets.yaml' directly"
                    )

    assert not violations, "Hardcoded paper target literals detected:\n" + "\n".join(violations)
