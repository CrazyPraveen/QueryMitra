PYTHON ?= python3
export PYTHONPATH := src

.PHONY: test test-unit test-integration demo serve eval synth retrain selftest coverage bench
test:
	@for t in tests/test_*.py tests/unit/test_*.py tests/integration/test_*.py; do echo $$t; OA_LLM_PROVIDER=mock $(PYTHON) $$t || exit 1; done

test-unit:
	@for t in tests/unit/test_*.py; do echo $$t; OA_LLM_PROVIDER=mock $(PYTHON) $$t || exit 1; done

test-integration:
	@for t in tests/integration/test_*.py; do echo $$t; OA_LLM_PROVIDER=mock $(PYTHON) $$t || exit 1; done

demo:
	$(PYTHON) -m ocientai.cli init-sample --db data/sample.db
	OA_LLM_PROVIDER=mock $(PYTHON) -m ocientai.cli run-all --db data/sample.db
	OA_LLM_PROVIDER=mock $(PYTHON) -m ocientai.cli ask --db data/sample.db "how many customers are there?"

eval:
	OA_LLM_PROVIDER=mock $(PYTHON) -m ocientai.cli eval --db data/sample.db

serve:
	$(PYTHON) -m ocientai.cli serve --db data/sample.db --port 8765

synth:
	$(PYTHON) -m ocientai.cli gen-synth --db data/sample.db

retrain:
	$(PYTHON) -m ocientai.cli retrain --db data/sample.db

selftest:
	$(PYTHON) -m ocientai.cli selftest

coverage:
	@if $(PYTHON) -c "import coverage" 2>/dev/null; then \
		$(PYTHON) -m coverage run --source=src/ocientai scripts/coverage_stdlib.py && \
		$(PYTHON) -m coverage report -m; \
	else \
		echo "coverage package not installed (pip install coverage for the full report);"; \
		echo "running stdlib-only coverage estimate instead:"; \
		$(PYTHON) scripts/coverage_stdlib.py; \
	fi

bench:
	OA_LLM_PROVIDER=mock $(PYTHON) -m ocientai.cli bench --db data/sample.db
