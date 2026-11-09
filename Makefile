.PHONY: install lint format typecheck test check data download clean-data validate-data synth events label baseline dataset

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

download:
	uv run trade-filter-ml download

clean-data:
	uv run trade-filter-ml clean

validate-data:
	uv run trade-filter-ml validate-data

data: download clean-data validate-data

synth:
	uv run trade-filter-ml synth --world null
	uv run trade-filter-ml synth --world planted

events:
	uv run trade-filter-ml events

label:
	uv run trade-filter-ml label

baseline:
	uv run trade-filter-ml baseline

dataset:
	uv run trade-filter-ml dataset
