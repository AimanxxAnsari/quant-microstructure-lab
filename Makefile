.PHONY: install hooks test lint typecheck record quality signs ofi microprice impact volatility seasonality itch h2 kraken-tape h2-kraken predict trade h3 passive qr execution h4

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

# make signs SOURCE=kraken runs a study on the Kraken tape instead of the ITCH day
SRC = $(if $(SOURCE),--source $(SOURCE))

quality:
	uv run python -m quant_micro.studies.quality_study $(if $(UNTIL),--until $(UNTIL))

signs:
	uv run python -m quant_micro.studies.signs_study $(SRC)

ofi:
	uv run python -m quant_micro.studies.ofi_study $(SRC)

microprice:
	uv run python -m quant_micro.studies.microprice_study $(SRC)

impact:
	uv run python -m quant_micro.studies.impact_study $(SRC)

volatility:
	uv run python -m quant_micro.studies.volatility_study $(SRC)

seasonality:
	uv run python -m quant_micro.studies.seasonality_study $(SRC)

predict:
	uv run python -m quant_micro.studies.prediction_study $(SRC)

trade:
	uv run python -m quant_micro.studies.trading_study $(SRC)

h3: predict trade

passive:
	uv run python -m quant_micro.studies.passive_study $(SRC)

qr:
	uv run python -m quant_micro.studies.qr_study $(SRC)

execution:
	uv run python -m quant_micro.studies.execution_study $(SRC)

h4: passive qr execution

ITCH_URL = https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/07302019.NASDAQ_ITCH50.gz

itch:
	mkdir -p data/itch
	curl -fL -C - -o data/itch/07302019.NASDAQ_ITCH50.gz "$(ITCH_URL)"
	gzip -t data/itch/07302019.NASDAQ_ITCH50.gz

h2: signs ofi microprice impact volatility seasonality

kraken-tape:
	uv run python -m quant_micro.studies.sources

h2-kraken: kraken-tape
	$(MAKE) h2 SOURCE=kraken
