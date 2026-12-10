.PHONY: install hooks test lint typecheck record quality signs ofi microprice impact volatility seasonality itch h2 kraken-tape h2-kraken predict trade h3 passive qr execution h4 cpp-test cpp-tsan cpp-check cpp-bench cpp-report h5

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

# H5: the C++ ITCH book. cpp-check needs the ITCH day (make itch); the whole-market Python run
# takes several minutes.
ITCH_DAY = data/itch/07302019.NASDAQ_ITCH50.gz

cpp-test:
	uv run cmake -B build/cpp -DCMAKE_BUILD_TYPE=Debug -DQML_WERROR=ON -DQML_SANITIZE=ON
	uv run cmake --build build/cpp -j
	uv run ctest --test-dir build/cpp --output-on-failure

cpp-tsan:
	uv run cmake -B build/tsan -DCMAKE_BUILD_TYPE=Debug -DQML_WERROR=ON -DQML_SANITIZE_THREAD=ON
	uv run cmake --build build/tsan -j
	TSAN_OPTIONS=halt_on_error=1 uv run ctest --test-dir build/tsan --output-on-failure

cpp-check:
	uv run python scripts/cpp_check.py $(ITCH_DAY) AAPL MSFT
	uv run python scripts/cpp_check.py $(ITCH_DAY)

cpp-bench:
	uv run cmake -B build/release -DCMAKE_BUILD_TYPE=Release -DQML_BUILD_TESTS=OFF -DQML_BUILD_BENCHMARKS=ON -DQML_WERROR=ON
	uv run cmake --build build/release -j
	build/release/qml_bench --benchmark_repetitions=5 --benchmark_report_aggregates_only=true --benchmark_out=build/release/cpp_bench_raw.json --benchmark_out_format=json

cpp-report:
	uv run python -m quant_micro.studies.cpp_study

h5: cpp-check cpp-bench cpp-report
