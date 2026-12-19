"""Unit tests for sketches (HyperLogLog/TDigestLite/CountMinSketch),
distcache (in-memory cache + scheduler lock, Redis via a fake client),
and aggcache (disabled-by-default + sqlite enabled path).

Aligned to the actual APIs:
- sketches.HyperLogLog(precision=12).add(x) / .estimate()
- sketches.TDigestLite().add(x) / .quantile(q)
- distcache.make_cache(config_dict) -> get/set/delete
- distcache.make_scheduler_lock(config) -> acquire(name) -> handle.release()
- aggcache.MaterialisedAggregateCache(conn, enabled=False)
      .get_or_compute(sql, compute) -> AggCacheResult (fallback when off)
"""
import json
import math
import sqlite3
import sys
import tempfile
import threading
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import raises, run_tests
from ocientai.services import aggcache, distcache, sketches
from ocientai.services.aggcache import MaterialisedAggregateCache
from ocientai.services.sketches import CountMinSketch, HyperLogLog, TDigestLite


class _Clock:
    def __init__(self, start=1000.0):
        self.now = start
    def __call__(self):
        return self.now
    def advance(self, seconds):
        self.now += seconds


# --------------------------------------------------------------- HyperLogLog
def test_hll_empty_duplicates_and_nulls():
    hll = HyperLogLog(precision=12)
    assert hll.estimate() == 0.0 and hll.added == 0
    for _ in range(1000):
        hll.add("same")
    assert abs(hll.estimate() - 1.0) < 0.1 and hll.added == 1000
    hll.add(None)
    hll.add(None)
    assert hll.added == 1000  # NULLs ignored, like COUNT(DISTINCT col)
    assert hll.count() == hll.estimate()


def test_hll_accuracy_at_precision_12():
    for n, tolerance in ((100, 0.10), (1000, 0.06), (10000, 0.06)):
        hll = HyperLogLog(precision=12).add_many(range(n))
        assert abs(hll.estimate() - n) <= tolerance * n, (n, hll.estimate())
    # type-tagged hashing: 1, "1" and True are three distinct values
    hll = HyperLogLog(precision=12).add_many([1, "1", True])
    assert abs(hll.estimate() - 3.0) < 0.1
    assert abs(sketches.approx_distinct(range(1000), precision=12) - 1000) < 60


def test_hll_estimate_monotonic_and_mergeable():
    left = HyperLogLog(precision=12)
    estimates = []
    for i in range(0, 5000, 500):
        left.add_many(range(i, i + 500))
        estimates.append(left.estimate())
    assert estimates == sorted(estimates)
    right = HyperLogLog(precision=12).add_many(range(5000, 10000))
    whole = HyperLogLog(precision=12).add_many(range(10000))
    assert left.merge(right) is left
    assert abs(left.estimate() - whole.estimate()) < 0.01 * 10000
    assert left.added == 10000
    with raises(ValueError):
        left.merge(HyperLogLog(precision=10))
    with raises(ValueError):
        HyperLogLog(precision=3)
    with raises(ValueError):
        HyperLogLog(precision=19)


def test_hll_dict_round_trip_is_json_serialisable():
    hll = HyperLogLog(precision=12).add_many(f"user-{i}" for i in range(2000))
    data = json.loads(json.dumps(hll.to_dict()))
    restored = HyperLogLog.from_dict(data)
    assert restored.precision == 12 and restored.added == 2000
    assert restored.estimate() == hll.estimate()
    data["registers_b64"] = "AAAA"  # truncated registers are corrupt
    with raises(ValueError):
        HyperLogLog.from_dict(data)


# --------------------------------------------------------------- TDigestLite
def test_tdigest_empty_and_single_value():
    digest = TDigestLite()
    assert digest.quantile(0.5) is None and digest.quantiles() == {}
    assert digest.cdf(1.0) is None and digest.mean is None and digest.count == 0
    digest.add(5)
    assert [digest.quantile(q) for q in (0.0, 0.5, 1.0)] == [5.0, 5.0, 5.0]
    assert digest.min_value == digest.max_value == digest.mean == 5.0


def test_tdigest_quantiles_uniform_distribution():
    digest = TDigestLite().add_many(range(1000))  # 0..999
    assert digest.count == 1000 and digest.mean == 499.5
    assert digest.quantile(0.0) == 0.0 and digest.quantile(1.0) == 999.0
    for q, expected in ((0.1, 99.5), (0.25, 249.5), (0.5, 499.5),
                        (0.9, 899.5), (0.95, 949.5), (0.99, 989.5)):
        assert abs(digest.quantile(q) - expected) <= 20, (q, digest.quantile(q))
    quantiles = [digest.quantile(q / 20) for q in range(21)]
    assert quantiles == sorted(quantiles)  # monotone in q
    assert set(digest.quantiles()) == {"p50", "p90", "p95", "p99"}
    assert digest.cdf(-1) == 0.0 and digest.cdf(999) == 1.0
    assert abs(digest.cdf(500) - 0.5) < 0.05


def test_tdigest_skips_non_finite_and_validates_input():
    digest = TDigestLite().add_many([1.0, math.nan, math.inf, -math.inf, 3.0])
    assert digest.count == 2 and digest.mean == 2.0
    with raises(ValueError):
        digest.quantile(-0.1)
    with raises(ValueError):
        digest.quantile(1.1)
    with raises(ValueError):
        digest.add(1.0, weight=0)
    with raises(ValueError):
        TDigestLite(compression=0)
    weighted = TDigestLite()
    weighted.add(10.0, weight=3)
    weighted.add(20.0, weight=1)
    assert weighted.count == 4 and weighted.mean == 12.5


def test_tdigest_merge_and_dict_round_trip():
    left = TDigestLite().add_many(range(500))
    right = TDigestLite().add_many(range(500, 1000))
    assert left.merge(right) is left
    assert left.count == 1000 and left.min_value == 0.0
    assert left.max_value == 999.0 and left.mean == 499.5
    assert abs(left.quantile(0.5) - 499.5) <= 20
    data = json.loads(json.dumps(left.to_dict()))
    restored = TDigestLite.from_dict(data)
    assert restored.count == left.count and restored.mean == left.mean
    assert abs(restored.quantile(0.95) - left.quantile(0.95)) < 1.0


def test_count_min_sketch_and_profile_helpers():
    cms = CountMinSketch().add_many(["a"] * 100 + ["b"] * 10
                                    + [f"x{i}" for i in range(50)] + [None])
    assert cms.total == 160
    assert cms.estimate("a") >= 100  # never under-counts
    assert cms.estimate("a") <= 110 and cms.estimate("b") >= 10
    restored = CountMinSketch.from_dict(json.loads(json.dumps(cms.to_dict())))
    assert restored.estimate("a") == cms.estimate("a")
    with raises(ValueError):
        cms.merge(CountMinSketch(width=16))
    profile = sketches.profile_sketches([1, 2, 3, "text", None, 4.5])
    assert profile["approx"] is True and profile["sample_size"] == 5
    assert profile["numeric_sample_size"] == 4
    assert abs(profile["approx_distinct_count"] - 5) < 0.5
    assert set(profile["approx_quantiles"]) == {"p50", "p90", "p95", "p99"}
    assert abs(sketches.approx_quantiles(range(100))["p50"] - 49.5) <= 5


# ------------------------------------------------------------- distcache: cache
def test_make_cache_defaults_to_in_memory():
    for config in (None, {}, {"scale": {}}, {"scale": {"cache_backend": "memory"}},
                   {"cache_backend": "memory"}):
        cache = distcache.make_cache(config)
        assert isinstance(cache, distcache.InMemoryCache)
        assert cache.backend == "memory"
    cache, lock = distcache.make_distributed({})
    assert cache.backend == "memory" and lock.backend == "memory"


def test_in_memory_cache_get_set_delete_stats():
    cache = distcache.make_cache({})
    assert cache.get("missing") is None
    assert cache.get("missing", "fallback") == "fallback"
    assert cache.set("k", {"rows": [1, 2]}) is True
    assert cache.get("k") == {"rows": [1, 2]}
    assert "k" in cache and "missing" not in cache
    cache.set("k", "overwritten")
    assert cache.get("k") == "overwritten"
    assert cache.delete("k") is True and cache.delete("k") is False
    assert cache.get("k") is None
    cache.set("a", 1)
    cache.clear()
    assert cache.get("a") is None
    stats = cache.stats()
    assert stats["backend"] == "memory" and stats["size"] == 0
    assert stats["hits"] >= 2 and stats["misses"] >= 2 and stats["sets"] == 3
    assert stats["deletes"] == 1


def test_in_memory_cache_deep_copy_isolation():
    cache = distcache.make_cache({})
    value = {"rows": [[1]]}
    cache.set("k", value)
    value["rows"][0].append(99)  # mutating the original must not leak in
    assert cache.get("k") == {"rows": [[1]]}
    cache.get("k")["rows"][0].append(99)  # nor mutating a returned copy
    assert cache.get("k") == {"rows": [[1]]}


def test_in_memory_cache_ttl_and_lru_eviction():
    clock = _Clock()
    cache = distcache.InMemoryCache(maxsize=3, clock=clock)
    cache.set("short", 1, ttl_seconds=10)
    cache.set("forever", 2)
    clock.advance(11)
    assert cache.get("short") is None and cache.get("forever") == 2
    defaulted = distcache.InMemoryCache(default_ttl_seconds=5, clock=clock)
    defaulted.set("k", "v")
    clock.advance(6)
    assert defaulted.get("k") is None
    lru = distcache.InMemoryCache(maxsize=3, clock=clock)
    for key in "abc":
        lru.set(key, key.upper())
    assert lru.get("a") == "A"  # refresh a; b is now least-recently-used
    lru.set("d", "D")
    assert lru.get("b") is None
    assert [lru.get(k) for k in "acd"] == ["A", "C", "D"]
    assert lru.stats()["evictions"] == 1 and lru.stats()["size"] == 3
    with raises(ValueError):
        distcache.InMemoryCache(maxsize=0)


# -------------------------------------------------------------- distcache: lock
def test_in_memory_lock_acquire_release_contention():
    lock = distcache.make_scheduler_lock({})
    assert isinstance(lock, distcache.InMemorySchedulerLock)
    handle = lock.acquire("nightly", ttl_seconds=60)
    assert handle is not None and handle.name == "nightly"
    assert lock.acquire("nightly") is None  # already held
    other = lock.acquire("hourly")
    assert other is not None and other.release() is True
    assert lock.stats()["held"] == ["nightly"]
    assert handle.release() is True
    assert handle.release() is False  # double release is a no-op
    again = lock.acquire("nightly")
    assert again is not None and again.release() is True
    with raises(ValueError):
        lock.acquire("bad", ttl_seconds=0)


def test_in_memory_lock_context_manager_and_wait():
    lock = distcache.make_scheduler_lock(None)
    with lock.locked("job") as got:
        assert got is True
        with lock.locked("job") as nested:
            assert nested is False
    handle = lock.acquire("job")
    threading.Timer(0.05, handle.release).start()
    started = time.monotonic()
    waited = lock.acquire("job", wait_seconds=2.0)
    assert waited is not None and waited.release() is True
    assert time.monotonic() - started < 2.0
    assert lock.acquire("job", wait_seconds=0) is not None


def test_in_memory_lock_expiry_extend_and_owner_only_release():
    clock = _Clock()
    lock = distcache.InMemorySchedulerLock(clock=clock)
    first = lock.acquire("job", ttl_seconds=10)
    clock.advance(6)
    assert first.extend(ttl_seconds=10) is True  # now expires at +16
    clock.advance(6)
    assert lock.acquire("job") is None  # extension held
    clock.advance(5)  # past the extended expiry: stealable
    second = lock.acquire("job", ttl_seconds=10)
    assert second is not None
    assert first.release() is False  # stale owner cannot release
    assert first.extend() is False
    assert second.release() is True


class _FakeRedis:
    """Minimal in-memory stand-in for the redis-py calls distcache uses."""
    def __init__(self):
        self.store = {}
        self.ttls = {}
    def get(self, key):
        return self.store.get(key)
    def set(self, key, value, nx=False, px=None):
        if nx and key in self.store:
            return None
        self.store[key] = value
        self.ttls[key] = px
        return True
    def delete(self, *keys):
        return sum(self.store.pop(k, None) is not None for k in keys)
    def scan_iter(self, match="*"):
        prefix = match.rstrip("*")
        return [k for k in list(self.store) if k.startswith(prefix)]
    def eval(self, script, numkeys, key, token, *extra):
        if self.store.get(key) != token:
            return 0
        if "del" in script:
            del self.store[key]
        else:
            self.ttls[key] = extra[0]
        return 1


def test_redis_cache_and_lock_via_fake_client():
    client = _FakeRedis()
    cache = distcache.make_cache({"scale": {"cache_backend": "redis"}},
                                 client=client)
    assert isinstance(cache, distcache.RedisCache) and cache.backend == "redis"
    assert cache.set("k", {"rows": [1]}, ttl_seconds=30) is True
    assert cache.get("k") == {"rows": [1]}
    assert client.ttls["ocientai:cache:k"] == 30000
    assert cache.get("missing", "fallback") == "fallback"
    client.store["ocientai:cache:bad"] = "not-json"
    assert cache.get("bad", "fallback") == "fallback"  # corrupt value degrades
    client.store["other-app:key"] = '"keep"'
    cache.clear()
    assert cache.get("k") is None and "other-app:key" in client.store
    assert cache.delete("k") is False

    lock = distcache.make_scheduler_lock(
        {"scale": {"scheduler_lock": "redis"}}, client=client)
    assert lock.backend == "redis"
    handle = lock.acquire("nightly", ttl_seconds=60)
    assert handle is not None and lock.acquire("nightly") is None
    assert handle.extend(ttl_seconds=120) is True
    assert client.ttls["ocientai:lock:nightly"] == 120000
    assert handle.release() is True
    assert lock.acquire("nightly") is not None


def test_redis_errors_degrade_instead_of_raising():
    class _Boom:
        def get(self, key):
            raise ConnectionError("down")
        def set(self, *a, **kw):
            raise ConnectionError("down")
        def delete(self, *a):
            raise ConnectionError("down")
        def scan_iter(self, match="*"):
            raise ConnectionError("down")
        def eval(self, *a):
            raise ConnectionError("down")
    cache = distcache.RedisCache(client=_Boom())
    assert cache.get("k", "fallback") == "fallback"
    assert cache.set("k", 1) is False and cache.delete("k") is False
    cache.clear()  # must not raise
    assert cache.stats()["errors"] >= 3
    lock = distcache.RedisSchedulerLock(client=_Boom())
    assert lock.acquire("job") is None  # fails closed, never double-runs


# ------------------------------------------------------------------- aggcache
SQL = "SELECT status, COUNT(*) FROM orders GROUP BY status"


def _compute_counter(rows=(("completed", 3), ("pending", 1))):
    calls = []
    def compute():
        calls.append(1)
        return ["status", "n"], list(rows)
    return compute, calls


def test_aggcache_disabled_by_default_runs_no_ddl():
    for cache in (MaterialisedAggregateCache(),
                  aggcache.make_agg_cache({}),
                  aggcache.make_agg_cache({"scale": {}}),
                  aggcache.make_agg_cache(None)):
        assert cache.enabled is False
        assert cache.ensure_schema() is False
        assert cache.get(SQL) is None
        assert cache.put(SQL, ["status"], [("x",)]) is False
        assert cache.invalidate() == 0 and cache.purge_expired() == 0
    conn = sqlite3.connect(":memory:")
    cache = MaterialisedAggregateCache(conn)  # disabled even with a connection
    compute, calls = _compute_counter()
    for _ in range(2):
        result = cache.get_or_compute(SQL, compute)
        assert result.hit is False
        assert result.columns == ["status", "n"]
        assert result.rows == [("completed", 3), ("pending", 1)]
    assert len(calls) == 2  # fallback: compute directly every time
    tables = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    assert tables == []  # no DDL, no writes while disabled
    assert cache.stats()["disabled_bypasses"] == 2


def test_aggcache_enabled_sqlite_hit_miss_and_fingerprint():
    conn = sqlite3.connect(":memory:")
    cache = aggcache.make_agg_cache(
        {"scale": {"aggregate_cache_enabled": True}}, conn)
    assert cache.enabled is True
    compute, calls = _compute_counter()
    first = cache.get_or_compute(SQL, compute, fingerprint="v1")
    second = cache.get_or_compute(SQL, compute, fingerprint="v1")
    assert first.hit is False and second.hit is True and len(calls) == 1
    assert second.rows == first.rows and second.columns == first.columns
    assert second.key == first.key
    # whitespace/semicolon variants of the same SQL share the key
    variant = "  SELECT   status, COUNT(*) FROM orders GROUP BY status; "
    assert cache.get_or_compute(variant, compute, fingerprint="v1").hit is True
    # a new data fingerprint (or params) misses instead of serving stale data
    assert cache.get_or_compute(SQL, compute, fingerprint="v2").hit is False
    assert cache.get_or_compute(SQL, compute, fingerprint="v1",
                                params=["x"]).hit is False
    assert len(calls) == 3
    stats = cache.stats()
    assert stats["hits"] >= 2 and stats["puts"] == 3 and stats["errors"] == 0
    # a second instance over the same DB sees the materialised aggregate
    other = MaterialisedAggregateCache(conn, enabled=True)
    assert other.get(SQL, fingerprint="v1").hit is True


def test_aggcache_ttl_expiry_invalidate_and_purge():
    clock = _Clock()
    conn = sqlite3.connect(":memory:")
    cache = MaterialisedAggregateCache(conn, enabled=True, ttl_seconds=10,
                                       clock=clock)
    compute, calls = _compute_counter()
    cache.get_or_compute(SQL, compute, fingerprint="v1")
    cache.get_or_compute(SQL, compute, fingerprint="v2")
    clock.advance(11)
    assert cache.get(SQL, fingerprint="v1") is None  # expired
    assert cache.purge_expired() == 1  # the other expired entry
    result = cache.get_or_compute(SQL, compute, fingerprint="v1")
    assert result.hit is False and len(calls) == 3
    cache.get_or_compute(SQL, compute, fingerprint="v2")
    assert cache.invalidate("v1") == 1
    assert cache.get(SQL, fingerprint="v1") is None
    assert cache.get(SQL, fingerprint="v2") is not None
    assert cache.invalidate() == 1  # everything left
    assert cache.get(SQL, fingerprint="v2") is None


def test_aggcache_connection_factory_and_adapter_paths():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "cache.db")
        cache = MaterialisedAggregateCache(
            lambda: sqlite3.connect(path), enabled=True)
        compute, calls = _compute_counter()
        assert cache.get_or_compute(SQL, compute).hit is False
        assert cache.get_or_compute(SQL, compute).hit is True
        assert len(calls) == 1

        class _Adapter:
            def _connect(self):
                return sqlite3.connect(path)
        via_adapter = MaterialisedAggregateCache(_Adapter(), enabled=True)
        assert via_adapter.get(SQL).hit is True  # same materialised table


def test_aggcache_errors_degrade_to_direct_compute():
    def _boom():
        raise RuntimeError("no DDL rights")
    cache = MaterialisedAggregateCache(_boom, enabled=True)
    compute, calls = _compute_counter()
    result = cache.get_or_compute(SQL, compute)
    assert result.hit is False and result.rows[0] == ("completed", 3)
    assert cache.get_or_compute(SQL, compute).hit is False
    assert len(calls) == 2
    stats = cache.stats()
    assert stats["degraded"] is True and stats["errors"] >= 1
    # enabled but no connection at all also degrades, never raises
    orphan = MaterialisedAggregateCache(None, enabled=True)
    assert orphan.get_or_compute(SQL, compute).hit is False


def test_aggcache_keys_normalisation_and_table_validation():
    assert aggcache.normalise_sql("  SELECT  a\nFROM t; ") == "SELECT a FROM t"
    cache = MaterialisedAggregateCache()
    key = cache.cache_key(SQL, "v1")
    assert key == cache.cache_key(SQL.replace(" ", "  ") + ";", "v1")
    assert key != cache.cache_key(SQL, "v2")
    assert key != cache.cache_key(SQL.lower(), "v1")  # case is preserved
    assert key != cache.cache_key(SQL, "v1", params=[1])
    with raises(ValueError):
        MaterialisedAggregateCache(table="bad; DROP TABLE x")
    with raises(ValueError):
        MaterialisedAggregateCache(table="123abc")


if __name__ == "__main__":
    run_tests(globals())
