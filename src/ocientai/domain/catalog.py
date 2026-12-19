"""Catalog domain models: what Run Metadata / Profiling / Glossary produce."""
from dataclasses import dataclass, field


@dataclass
class Column:
    name: str
    data_type: str = ""
    nullable: bool = True
    is_primary_key: bool = False
    comment: str = ""
    # profiling (filled by Run Profiling)
    distinct_count: int | None = None
    distinct_approx: bool = False  # True when estimated from a sample (huge tables)
    distinct_values: list = field(default_factory=list)
    null_pct: float | None = None
    min_value: object = None
    max_value: object = None
    sample_values: list = field(default_factory=list)
    pii_tag: str = ""
    entropy: float | None = None
    cardinality_ratio: float | None = None
    histogram: list = field(default_factory=list)
    quality_score: float | None = None
    # approximate sketch stats from profile sample values (services/sketches):
    # HyperLogLog distinct estimate + t-digest-lite quantiles. Always
    # labelled approx_* -- never a substitute for exact distinct_count.
    approx_distinct_count: float | None = None
    approx_quantiles: dict = field(default_factory=dict)  # {"p50":..,"p95":..}
    approx_stats_meta: dict = field(default_factory=dict)  # method/sample_size


@dataclass
class Table:
    name: str
    schema: str = "main"
    kind: str = "table"            # table | view
    columns: list[Column] = field(default_factory=list)
    row_count: int | None = None
    comment: str = ""
    time_key: str = ""             # Ocient TimeKey column, if any
    clustering_key: list[str] = field(default_factory=list)
    indexes: list[dict] = field(default_factory=list)
    profile_sampled: bool = False  # profiling used a sample, not a full scan
    profile_sample_size: int | None = None
    quality_score: float | None = None
    freshness: dict = field(default_factory=dict)

    @property
    def qualified(self) -> str:
        return f"{self.schema}.{self.name}" if self.schema not in ("", "main") else self.name

    def column(self, name: str) -> Column | None:
        return next((c for c in self.columns if c.name.lower() == name.lower()), None)


@dataclass
class Join:
    left_table: str
    left_column: str
    right_table: str
    right_column: str
    source: str = "inferred"       # declared | inferred


@dataclass
class Catalog:
    database: str = ""
    adapter: str = ""
    tables: list[Table] = field(default_factory=list)
    joins: list[Join] = field(default_factory=list)

    def table(self, name: str) -> Table | None:
        return next((t for t in self.tables if t.name.lower() == name.lower()
                     or t.qualified.lower() == name.lower()), None)


@dataclass
class GlossaryTerm:
    term: str
    definition: str
    synonyms: list[str] = field(default_factory=list)
    maps_to: str = ""              # e.g. "orders.amount" or a metric expression
    kind: str = "term"             # term | metric | entity
    source: str = "auto"           # auto | human
    version: int = 1
