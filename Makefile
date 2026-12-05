.PHONY: install hooks test lint typecheck record quality signs ofi microprice impact volatility

install:
	uv sync --all-groups

hooks:
	uv run pre-commit install

test:
	uv run pytest

lint:
	uv run ruff check . && uv run ruff format --check .

typecheck:
	uv run mypy

record:
	uv run python -m quant_micro.recorder

quality:
	uv run python -m quant_micro.studies.quality_study $(if $(UNTIL),--until $(UNTIL))

signs:
	uv run python -m quant_micro.studies.signs_study

ofi:
	uv run python -m quant_micro.studies.ofi_study

microprice:
	uv run python -m quant_micro.studies.microprice_study

impact:
	uv run python -m quant_micro.studies.impact_study

volatility:
	uv run python -m quant_micro.studies.volatility_study
