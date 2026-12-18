PYTHON ?= python3
export PYTHONPATH := src

.PHONY: test demo serve eval synth retrain selftest coverage
test:
	@for t in tests/test_*.py; do echo $$t; $(PYTHON) $$t || exit 1; done

demo:
	$(PYTHON) -m querymitra.cli init-sample --db data/sample.db
	QM_LLM_PROVIDER=mock $(PYTHON) -m querymitra.cli run-all --db data/sample.db
	QM_LLM_PROVIDER=mock $(PYTHON) -m querymitra.cli ask --db data/sample.db "how many customers are there?"

eval:
	QM_LLM_PROVIDER=mock $(PYTHON) -m querymitra.cli eval --db data/sample.db

serve:
	$(PYTHON) -m querymitra.cli serve --db data/sample.db --port 8765

synth:
	$(PYTHON) -m querymitra.cli gen-synth --db data/sample.db

retrain:
	$(PYTHON) -m querymitra.cli retrain --db data/sample.db

selftest:
	$(PYTHON) -m querymitra.cli selftest

coverage:
	$(PYTHON) -m coverage run -m querymitra.cli selftest && $(PYTHON) -m coverage report -m --include="src/querymitra/*" || echo "install coverage first: pip install coverage"
