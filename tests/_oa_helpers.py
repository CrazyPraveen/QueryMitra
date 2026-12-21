"""Shared helpers for unit/integration tests (not collected by pytest)."""
import os
import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("OA_LLM_PROVIDER", "mock")
os.environ["OA_LLM_PROVIDER"] = "mock"
# Never let a developer shell leak adapter/auth selection into tests.
for _var in ("OA_DB_ADAPTER", "OA_DB_PATH", "OA_DB_NAME", "OA_API_KEY",
             "OA_LLM_ONLY"):
    os.environ.pop(_var, None)


def run_tests(namespace):
    """Standalone runner: run every test_* function, print ok, fail loudly."""
    tests = [(n, f) for n, f in sorted(namespace.items())
             if n.startswith("test_") and callable(f)]
    assert tests, "no tests found in file"
    for name, fn in tests:
        fn()
        print("passed", name)
    print(f"ok ({len(tests)} tests)")


@contextmanager
def raises(exc_type, match=""):
    try:
        yield
    except exc_type as exc:
        if match:
            assert match.lower() in str(exc).lower(), f"{match!r} not in {exc!r}"
        return
    raise AssertionError(f"expected {exc_type.__name__} to be raised")


@contextmanager
def env(**values):
    """Set/remove env vars (value None removes), restoring afterwards."""
    old = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def make_config(tmp=None, **overrides):
    from ocientai.config import load_config
    config = load_config(ROOT / "config" / "app.toml")
    if tmp is not None:
        object.__setattr__(config, "store_path", str(Path(tmp) / "store.db"))
    for key, value in overrides.items():
        object.__setattr__(config, key, value)
    return config


def make_app(tmp, run_all=False, **config_overrides):
    from ocientai.api.server import App
    from ocientai.services.sample import create_sample_db
    db = create_sample_db(str(Path(tmp) / "sample.db"))
    app = App(make_config(tmp, **config_overrides), db, adapter_name="sqlite")
    if run_all:
        app.run("all")
    return app


def sample_catalog(adapter="sqlite"):
    """Small hand-built catalog (no DB) for pure-function tests."""
    from ocientai.domain.catalog import Catalog, Column, Join, Table
    customers = Table(name="customers", row_count=200, columns=[
        Column("customer_id", "INTEGER", nullable=False, is_primary_key=True),
        Column("customer_name", "TEXT", pii_tag="name"),
        Column("email", "TEXT", pii_tag="email"),
        Column("city", "TEXT", distinct_count=2,
               distinct_values=["Chennai", "Mumbai"]),
        Column("segment", "TEXT", distinct_count=2,
               distinct_values=["retail", "wholesale"]),
    ])
    orders = Table(name="orders", row_count=2000, columns=[
        Column("order_id", "INTEGER", nullable=False, is_primary_key=True),
        Column("customer_id", "INTEGER"),
        Column("order_ts", "TEXT"),
        Column("status", "TEXT", distinct_count=2,
               distinct_values=["completed", "pending"]),
        Column("total_amount", "REAL"),
        Column("channel", "TEXT", distinct_count=2,
               distinct_values=["app", "web"]),
    ])
    products = Table(name="products", row_count=50, columns=[
        Column("product_id", "INTEGER", nullable=False, is_primary_key=True),
        Column("category", "TEXT", distinct_count=2,
               distinct_values=["electronics", "grocery"]),
        Column("unit_price", "REAL"),
    ])
    return Catalog(database="test", adapter=adapter,
                   tables=[customers, orders, products],
                   joins=[Join("orders", "customer_id",
                               "customers", "customer_id", "declared")])
