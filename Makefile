PYTHON ?= python3
export PYTHONPATH := src

.PHONY: test demo serve
test:
	$(PYTHON) -m pytest -q 2>/dev/null || $(PYTHON) -m unittest discover -s tests -v

demo:
	$(PYTHON) -m querymitra.cli init-sample --db data/sample.db
	QM_LLM_PROVIDER=mock $(PYTHON) -m querymitra.cli run-all --db data/sample.db
	QM_LLM_PROVIDER=mock $(PYTHON) -m querymitra.cli ask --db data/sample.db "how many customers are there?"

serve:
	$(PYTHON) -m querymitra.cli serve --db data/sample.db --port 8765
