.PHONY: install lint format typecheck test check data download clean-data validate-data events label baseline dataset synth smoke e1 e2 e3 e4 e5 experiments final all

install:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test

# --- data and dataset (dev period only) ---
download:
	uv run trade-filter-ml download

clean-data:
	uv run trade-filter-ml clean

validate-data:
	uv run trade-filter-ml validate-data

data: download clean-data validate-data

events:
	uv run trade-filter-ml events

label:
	uv run trade-filter-ml label

baseline:
	uv run trade-filter-ml baseline

dataset:
	uv run trade-filter-ml dataset

synth:
	uv run trade-filter-ml synth --world null
	uv run trade-filter-ml synth --world planted

# --- experiments (each writes reports/experiments/<name>/<timestamp>/) ---
smoke:
	uv run trade-filter-ml smoke

e1:
	uv run trade-filter-ml run configs/experiments/e1_model_family.yaml

e2:
	uv run trade-filter-ml run configs/experiments/e2_feature_groups.yaml

e3:
	uv run trade-filter-ml run configs/experiments/e3_training_scope.yaml

e4:
	uv run trade-filter-ml run configs/experiments/e4_decision_rule.yaml

e5:
	uv run trade-filter-ml run configs/experiments/e5_tuning_budget.yaml

experiments: e1 e2 e3 e4 e5

# Touches the holdout once; refused unless preregistration.md is committed and the tree is clean.
final:
	uv run trade-filter-ml run configs/experiments/final.yaml

# Full reproduction of the development study (the holdout run stays a deliberate, separate step).
all: data events label baseline dataset smoke experiments
