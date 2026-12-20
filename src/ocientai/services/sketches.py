"""Approximate streaming sketches: HyperLogLog, t-digest-lite, Count-Min.

Stdlib only, no hard dependencies. These give bounded-memory estimates
for profiling huge tables where exact COUNT(DISTINCT ...) / percentile
scans are too expensive, and where only a bounded sample of values ever
leaves the database:

- :class:`HyperLogLog` -- approximate distinct count (relative error
  ~1.04/sqrt(2**precision); ~0.8% at the default precision=14).
- :class:`TDigestLite` -- approximate quantiles (p50/p90/p95/p99 ...)
  from mergeable centroids; exact min/max/count are tracked alongside.
- :class:`CountMinSketch` -- approximate frequencies for heavy hitters.

All three are mergeable (same parameters) and round-trip through plain
JSON-serialisable dicts (``to_dict`` / ``from_dict``) so a profile can
persist them. Every estimate is approximate by construction -- callers
must label it as such (see ``approx_*`` fields on
``ocientai.domain.catalog.Column``); never present sketch output as an
exact statistic.
"""
from __future__ import annotations

import base64
import hashlib
import math
from collections.abc import Hashable, Iterable
from typing import Any

from ocientai.core.logging_setup import get_logger
from ocientai.services.tuning import tune_list

log = get_logger("sketches")

__all__ = [
    "HyperLogLog",
    "TDigestLite",
    "CountMinSketch",
    "approx_distinct",
    "approx_quantiles",
    "profile_sketches",
    "DEFAULT_QUANTILES",
]

DEFAULT_QUANTILES: tuple[float, ...] = tuple(
    tune_list("sketches", "quantiles", [0.5, 0.9, 0.95, 0.99]))


def _stable_hash64(value: Any) -> int:
    """64-bit hash stable across processes (unlike ``hash()``).

    Type-tagged so ``1``, ``"1"`` and ``True`` are distinct values, which
    matches how a database would count them as distinct.
    """
    if isinstance(value, bytes):
        raw = b"bytes:" + value
    elif isinstance(value, bool):  # before int: bool is an int subclass
        raw = b"bool:" + (b"1" if value else b"0")
    elif value is None:
        raw = b"none:"
    else:
        raw = f"{type(value).__name__}:{value!r}".encode("utf-8", "replace")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


class HyperLogLog:
    """HyperLogLog approximate distinct counter (Flajolet et al.)."""

    def __init__(self, precision: int = 14) -> None:
        if not 4 <= precision <= 18:
            raise ValueError("precision must be between 4 and 18")
        self.precision = precision
        self.m = 1 << precision
        self.registers = bytearray(self.m)
        self._added = 0

    def add(self, value: Hashable) -> None:
        if value is None:
            return  # SQL COUNT(DISTINCT col) ignores NULLs; mirror that
        h = _stable_hash64(value)
        idx = h >> (64 - self.precision)
        rest = (h << self.precision) & ((1 << 64) - 1)
        # rho = position of first 1-bit in the remaining bits (+1)
        rho = 65 - rest.bit_length() if rest else 64 - self.precision + 1
        if rho > self.registers[idx]:
            self.registers[idx] = rho
        self._added += 1

    def add_many(self, values: Iterable[Hashable]) -> "HyperLogLog":
        for value in values:
            self.add(value)
        return self

    def estimate(self) -> float:
        """Approximate distinct count (bias-corrected, small/large range)."""
        m = self.m
        if m == 16:
            alpha = 0.673
        elif m == 32:
            alpha = 0.697
        elif m == 64:
            alpha = 0.709
        else:
            alpha = 0.7213 / (1.0 + 1.079 / m)
        harmonic = sum(2.0 ** -r for r in self.registers)
        est = alpha * m * m / harmonic
        zeros = self.registers.count(0)
        if est <= 2.5 * m and zeros:  # small range: linear counting
            est = m * math.log(m / zeros)
        elif est > (1 << 64) / 30.0:  # large range correction
            est = -(1 << 64) * math.log(1.0 - est / (1 << 64))
        return float(est)

    # ``count`` alias: reads naturally next to exact distinct_count.
    count = estimate

    @property
    def added(self) -> int:
        """Values offered to :meth:`add` (including duplicates/NULL skips excluded)."""
        return self._added

    def merge(self, other: "HyperLogLog") -> "HyperLogLog":
        if other.precision != self.precision:
            raise ValueError("cannot merge HyperLogLog with different precision")
        for i, rho in enumerate(other.registers):
            if rho > self.registers[i]:
                self.registers[i] = rho
        self._added += other._added
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "hyperloglog",
            "precision": self.precision,
            "registers_b64": base64.b64encode(bytes(self.registers)).decode("ascii"),
            "added": self._added,
            "approx_distinct": round(self.estimate(), 3),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HyperLogLog":
        sketch = cls(precision=int(data["precision"]))
        registers = base64.b64decode(data["registers_b64"])
        if len(registers) != sketch.m:
            raise ValueError("corrupt HyperLogLog registers")
        sketch.registers = bytearray(registers)
        sketch._added = int(data.get("added", 0))
        return sketch


class TDigestLite:
    """Mergeable approximate quantile sketch (t-digest, simplified).

    Values are buffered, then compressed into weighted centroids whose
    allowed weight shrinks toward the tails (scale ~ q*(1-q)), so tail
    quantiles (p95/p99) stay accurate with few centroids. ``compression``
    roughly bounds the centroid count; higher = more accurate.
    """

    def __init__(self, compression: float = 100.0) -> None:
        if compression <= 0:
            raise ValueError("compression must be positive")
        self.compression = float(compression)
        self._centroids: list[list[float]] = []  # [mean, weight], sorted by mean
        self._buffer: list[tuple[float, float]] = []
        self.count = 0.0
        self.min_value: float | None = None
        self.max_value: float | None = None
        self._sum = 0.0

    def add(self, value: float, weight: float = 1.0) -> None:
        x = float(value)
        if math.isnan(x) or math.isinf(x):
            log.debug("t-digest-lite skipping non-finite value %r", value)
            return
        if weight <= 0:
            raise ValueError("weight must be positive")
        self._buffer.append((x, float(weight)))
        self.count += weight
        self._sum += x * weight
        self.min_value = x if self.min_value is None else min(self.min_value, x)
        self.max_value = x if self.max_value is None else max(self.max_value, x)
        if len(self._buffer) >= max(64, int(self.compression) * 5):
            self._compress()

    def add_many(self, values: Iterable[float]) -> "TDigestLite":
        for value in values:
            self.add(value)
        return self

    def _max_weight(self, q: float) -> float:
        """Largest centroid weight allowed near quantile ``q``."""
        return max(1.0, (4.0 * self.count / self.compression) * q * (1.0 - q))

    def _compress(self) -> None:
        if not self._buffer:
            return
        points = sorted(self._centroids + [[x, w] for x, w in self._buffer])
        self._buffer = []
        if self.count == 0:
            self._centroids = []
            return
        merged: list[list[float]] = []
        cumulative = 0.0  # weight before current centroid
        for mean, weight in points:
            if merged:
                q = (cumulative + merged[-1][1] / 2.0) / self.count
                if merged[-1][1] + weight <= self._max_weight(q):
                    total = merged[-1][1] + weight
                    merged[-1][0] += (mean - merged[-1][0]) * weight / total
                    merged[-1][1] = total
                    continue
                cumulative += merged[-1][1]
            merged.append([mean, weight])
        self._centroids = merged

    @property
    def centroids(self) -> list[tuple[float, float]]:
        self._compress()
        return [(mean, weight) for mean, weight in self._centroids]

    @property
    def mean(self) -> float | None:
        return self._sum / self.count if self.count else None

    def quantile(self, q: float) -> float | None:
        """Approximate value at quantile ``q`` in [0, 1]; None if empty."""
        if not 0.0 <= q <= 1.0:
            raise ValueError("q must be between 0 and 1")
        self._compress()
        if not self._centroids or self.count == 0:
            return None
        if q == 0.0:
            return self.min_value
        if q == 1.0:
            return self.max_value
        target = q * self.count
        cumulative = 0.0
        prev_mean, prev_mid = self._centroids[0][0], 0.0
        for mean, weight in self._centroids:
            mid = cumulative + weight / 2.0  # centroid represents its midpoint
            if target <= mid:
                if mid == prev_mid:
                    return mean
                frac = (target - prev_mid) / (mid - prev_mid)
                return prev_mean + frac * (mean - prev_mean)
            prev_mean, prev_mid = mean, mid
            cumulative += weight
        # target in the upper half of the last centroid: head for max
        if self.max_value is not None and self.count > prev_mid:
            frac = (target - prev_mid) / (self.count - prev_mid)
            return prev_mean + frac * (self.max_value - prev_mean)
        return prev_mean

    def quantiles(self, qs: Iterable[float] = DEFAULT_QUANTILES) -> dict[str, float]:
        """``{"p50": ..., "p95": ...}`` for the requested quantiles."""
        out: dict[str, float] = {}
        for q in qs:
            value = self.quantile(q)
            if value is not None:
                out[f"p{int(round(q * 100))}"] = round(value, 6)
        return out

    def cdf(self, x: float) -> float | None:
        """Approximate fraction of values <= ``x``; None if empty."""
        self._compress()
        if not self._centroids or self.count == 0:
            return None
        if self.min_value is not None and x < self.min_value:
            return 0.0
        if self.max_value is not None and x >= self.max_value:
            return 1.0
        cumulative = 0.0
        prev_mean, prev_mid = self._centroids[0][0], 0.0
        for mean, weight in self._centroids:
            mid = cumulative + weight / 2.0
            if x <= mean:
                if mean == prev_mean:
                    return mid / self.count
                frac = (x - prev_mean) / (mean - prev_mean)
                return (prev_mid + frac * (mid - prev_mid)) / self.count
            prev_mean, prev_mid = mean, mid
            cumulative += weight
        return min(1.0, prev_mid / self.count)

    def merge(self, other: "TDigestLite") -> "TDigestLite":
        other._compress()
        for mean, weight in other._centroids:
            self._buffer.append((mean, weight))
        self.count += other.count
        self._sum += other._sum
        if other.min_value is not None:
            self.min_value = (other.min_value if self.min_value is None
                              else min(self.min_value, other.min_value))
        if other.max_value is not None:
            self.max_value = (other.max_value if self.max_value is None
                              else max(self.max_value, other.max_value))
        self._compress()
        return self

    def to_dict(self) -> dict[str, Any]:
        self._compress()
        return {
            "kind": "t-digest-lite",
            "compression": self.compression,
            "centroids": [[round(m, 6), w] for m, w in self._centroids],
            "count": self.count,
            "min": self.min_value,
            "max": self.max_value,
            "sum": self._sum,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TDigestLite":
        digest = cls(compression=float(data.get("compression", 100.0)))
        digest._centroids = [[float(m), float(w)] for m, w in data["centroids"]]
        digest.count = float(data["count"])
        digest.min_value = data.get("min")
        digest.max_value = data.get("max")
        digest._sum = float(data.get("sum", 0.0))
        return digest


class CountMinSketch:
    """Approximate frequency counter (never under-counts, may over-count)."""

    def __init__(self, width: int = 2048, depth: int = 4) -> None:
        if width <= 0 or depth <= 0:
            raise ValueError("width and depth must be positive")
        self.width = width
        self.depth = depth
        self._table = [[0] * width for _ in range(depth)]
        self.total = 0

    def _indexes(self, value: Hashable) -> list[int]:
        h1 = _stable_hash64(value)
        h2 = _stable_hash64(("cms-seed", h1)) | 1  # odd step, double hashing
        return [(h1 + i * h2) % self.width for i in range(self.depth)]

    def add(self, value: Hashable, count: int = 1) -> None:
        if value is None:
            return
        for row, idx in enumerate(self._indexes(value)):
            self._table[row][idx] += count
        self.total += count

    def add_many(self, values: Iterable[Hashable]) -> "CountMinSketch":
        for value in values:
            self.add(value)
        return self

    def estimate(self, value: Hashable) -> int:
        return min(self._table[row][idx]
                   for row, idx in enumerate(self._indexes(value)))

    def merge(self, other: "CountMinSketch") -> "CountMinSketch":
        if (other.width, other.depth) != (self.width, self.depth):
            raise ValueError("cannot merge CountMinSketch with different shape")
        for row in range(self.depth):
            for col in range(self.width):
                self._table[row][col] += other._table[row][col]
        self.total += other.total
        return self

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "count-min", "width": self.width, "depth": self.depth,
                "table": self._table, "total": self.total}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CountMinSketch":
        sketch = cls(width=int(data["width"]), depth=int(data["depth"]))
        sketch._table = [[int(v) for v in row] for row in data["table"]]
        sketch.total = int(data.get("total", 0))
        return sketch


def _numeric(values: Iterable[Any]) -> list[float]:
    """Finite floats from int/float/Decimal-like values (bool excluded)."""
    out: list[float] = []
    for value in values:
        if value is None or isinstance(value, bool):
            continue
        try:
            number = float(value)  # int, float, Decimal, numeric string
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            out.append(number)
    return out


def approx_distinct(values: Iterable[Hashable], precision: int = 14) -> float:
    """HyperLogLog distinct estimate over ``values`` (NULLs ignored)."""
    return HyperLogLog(precision=precision).add_many(values).estimate()


def approx_quantiles(values: Iterable[Any],
                     qs: Iterable[float] = DEFAULT_QUANTILES) -> dict[str, float]:
    """t-digest-lite quantiles over the numeric subset of ``values``."""
    return TDigestLite().add_many(_numeric(values)).quantiles(qs)


def profile_sketches(values: Iterable[Any]) -> dict[str, Any]:
    """Labelled approximate stats for one column's profile sample values.

    Returns a JSON-serialisable dict; ``approx`` is always True so no
    consumer can mistake these for exact profile statistics. Quantiles
    cover only the numeric subset (empty dict for text columns).
    """
    materialised = [v for v in values if v is not None]
    hll = HyperLogLog().add_many(materialised)
    numbers = _numeric(materialised)
    digest = TDigestLite().add_many(numbers)
    return {
        "approx": True,
        "method": "hyperloglog+t-digest-lite",
        "sample_size": len(materialised),
        "approx_distinct_count": round(hll.estimate(), 3),
        "approx_quantiles": digest.quantiles(),
        "numeric_sample_size": len(numbers),
    }
