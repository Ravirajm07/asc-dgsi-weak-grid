.PHONY: data data-fast calibrate evaluate report serve test lint

PYTHON := .venv/Scripts/python.exe
PYTEST := .venv/Scripts/pytest.exe
RUFF := .venv/Scripts/ruff.exe
UVICORN := .venv/Scripts/uvicorn.exe

data:
	$(PYTHON) -m src.data_gen.scenarios --n-scenarios 5000

data-fast:
	$(PYTHON) -m src.data_gen.scenarios --fast --n-scenarios 500

calibrate:
	$(PYTHON) -m src.calibration.calibrate

evaluate:
	$(PYTHON) -m src.evaluation.case_studies
	$(PYTHON) -m src.evaluation.baselines
	$(PYTHON) -m src.evaluation.ablation
	$(PYTHON) -m src.evaluation.tables
	$(PYTHON) -m src.evaluation.figures

report:
	$(PYTHON) -m src.calibration.report

serve:
	$(UVICORN) src.api.main:app --host 0.0.0.0 --port 8000 --reload

test:
	$(PYTEST) -q

lint:
	$(RUFF) check src tests
