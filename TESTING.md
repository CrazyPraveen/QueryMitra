# Testing OcientAI

Tests live in the repo under `tests/` and need **zero installs** — Python 3.11+
standard library only. Every test file also runs standalone.

## One command (laptop)

```bash
make test        # all 53 files: tests/ + tests/unit/ (30) + tests/integration/ (6)
make test-unit / make test-integration   # subsets
make selftest    # test suite + demo (sample DB, Run All, ask) + eval, pass/fail summary
```

No `make`? Equivalent:

```bash
for t in tests/test_*.py; do PYTHONPATH=src python3 "$t" || break; done
PYTHONPATH=src python3 -m ocientai.cli selftest
```

Run a single file:

```bash
PYTHONPATH=src python3 tests/test_scope_guards.py
```

## Optional: pytest

```bash
pip install pytest
python3 -m pytest            # config in pyproject.toml ([tool.pytest.ini_options])
python3 -m pytest tests/test_scope_guards.py -q
```

## Optional: coverage

```bash
pip install coverage
make coverage                # coverage pkg if installed, else stdlib estimate
                             # (scripts/coverage_stdlib.py; last measured 91.4%)
```

## GitHub Actions

CI workflow (`.github/workflows/ci.yml` in the repo) runs on every push/PR:

```yaml
- uses: actions/checkout@v4
- uses: actions/setup-python@v5
  with: { python-version: "3.12" }
- run: make test
- run: make selftest
```

Note: the workflow file itself must be added via the GitHub web UI if the
pushing integration lacks the `workflows` permission.

## GitHub Codespaces

Open the repo in a Codespace, then in the terminal:

```bash
make selftest
make demo
make serve    # then open the forwarded port 8765
```

No setup step is required; the core is stdlib-only. Optional extras
(`pip install -e ".[api]"`, database drivers, Ollama models) are only for
live integrations and are not needed for tests — adapters are fake-tested.
