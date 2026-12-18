import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import run_tests
from ocientai.services import security


class _Headers(dict):
    def get(self, key, default=None):
        for k, v in self.items():
            if k.lower() == key.lower():
                return v
        return default


def test_check_api_key_modes():
    assert security.check_api_key("", None) is True       # local-dev open
    assert security.check_api_key("", "anything") is True
    assert security.check_api_key("sekret", "sekret") is True
    assert security.check_api_key("sekret", "wrong") is False
    assert security.check_api_key("sekret", None) is False
    assert security.check_api_key("sekret", "") is False
    assert security.check_api_key("sekret", "sekret ") is False  # exact match


def test_extract_api_key_headers():
    assert security.extract_api_key(_Headers({"X-API-Key": "k1"})) == "k1"
    assert security.extract_api_key(
        _Headers({"Authorization": "Bearer k2"})) == "k2"
    assert security.extract_api_key(
        _Headers({"Authorization": "bearer  k3 "})) == "k3"
    # explicit header wins over bearer
    assert security.extract_api_key(_Headers(
        {"X-API-Key": "k1", "Authorization": "Bearer k2"})) == "k1"
    assert security.extract_api_key(_Headers({})) is None
    assert security.extract_api_key(
        _Headers({"Authorization": "Basic abc"})) is None


def test_rate_limiter_token_bucket_deterministic():
    limiter = security.RateLimiter(per_minute=3)
    assert [limiter.allow("1.2.3.4", now=1000.0) for _ in range(4)] == \
        [True, True, True, False]
    # other clients have their own bucket
    assert limiter.allow("5.6.7.8", now=1000.0) is True
    # 20 seconds later one token (3/min) has refilled
    assert limiter.allow("1.2.3.4", now=1020.0) is True
    assert limiter.allow("1.2.3.4", now=1020.0) is False
    # bucket never exceeds capacity after a long idle gap
    assert [limiter.allow("1.2.3.4", now=99999.0) for _ in range(4)] == \
        [True, True, True, False]


def test_rate_limiter_disabled():
    for limit in (0, -1):
        limiter = security.RateLimiter(per_minute=limit)
        assert all(limiter.allow("c", now=float(i)) for i in range(50))


if __name__ == "__main__":
    run_tests(globals())
