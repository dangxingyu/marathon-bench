"""Core data models, token budget presets (10B / 50B), and domain mix specifications."""

from __future__ import annotations

from enum import Enum
from typing import Literal

import xxhash
from pydantic import BaseModel, Field, model_validator

from .temporal import TimePrecision, compute_available_after_epoch

BASE_ERA_START = 1980
BASE_ERA_END = 2000
ANCHOR_START = 2001
ANCHOR_END = 2026
DEFAULT_MAX_TOKENS = 10_000_000_000  # 10B token default ceiling

BUDGET_PRESETS: dict[str, int] = {
    "mini": 100_000_000,       # 100M tokens (fast laptop experiment)
    "1b": 1_000_000_000,       # 1B tokens
    "10b": 10_000_000_000,     # 10B tokens (CL Speedrun standard)
    "50b": 50_000_000_000,     # 50B tokens (large-scale CL pretraining)
}


class Domain(str, Enum):
    SCIENCE = "science"
    WEB = "web"
    WIKI = "wiki"
    NEWS = "news"
    STANDARDS = "standards"
    CODE = "code"
    FORUM = "forum"
    FINANCE = "finance"
    POLICY = "policy"
    LAW = "law"


# Balanced target domain ceilings per year so no single noisy bulk source crowds out high-signal domains.
# When a domain is underrepresented in early eras (e.g. web in 1982), unused budget spills over cleanly.
DEFAULT_DOMAIN_CAPS: dict[str, float] = {
    Domain.WEB.value: 0.45,
    Domain.SCIENCE.value: 0.25,
    Domain.NEWS.value: 0.20,
    Domain.WIKI.value: 0.15,
    Domain.CODE.value: 0.15,
    Domain.LAW.value: 0.15,
    Domain.POLICY.value: 0.15,
    Domain.FINANCE.value: 0.15,
    Domain.FORUM.value: 0.15,
    Domain.STANDARDS.value: 0.10,
}


class Document(BaseModel):
    """A single causally timestamped document in the Chronicle archive."""

    doc_id: str = Field(..., description="Stable unique identifier")
    year: int = Field(..., ge=BASE_ERA_START, le=ANCHOR_END)
    timestamp: str = Field(..., description="ISO-8601 UTC timestamp (strictly <= end of `year`)")
    source: str = Field(..., description="Connector / dataset origin (e.g. rfc, openalex, fineweb, cc_news)")
    domain: Domain = Field(..., description="High-level content category")
    title: str = Field(default="")
    text: str = Field(..., min_length=1)
    url: str = Field(default="")
    causal_proof: str = Field(
        ...,
        description="Provenance proving the text existed at `timestamp` (e.g. arxiv-v1, wiki-revid, wayback-cdx)",
    )
    token_count: int = Field(default=0, ge=0)
    quality_score: float = Field(default=1.0, ge=0.0, le=1.0)
    language: str = Field(default="en")
    split: Literal["train", "eval"] = Field(default="train")
    topic_cluster: str = Field(default="general", description="Auto-assigned yearly topic cluster label")
    time_precision: TimePrecision = Field(
        default="second",
        description="Native timestamp precision: second | minute | day | month | year",
    )
    available_after_epoch: int = Field(
        default=0,
        description="Conservative upper-bound UTC Unix epoch at which this doc is causally visible",
    )

    @model_validator(mode="after")
    def _ensure_available_after(self) -> "Document":
        if self.available_after_epoch == 0:
            self.available_after_epoch = compute_available_after_epoch(
                self.timestamp, self.year, self.time_precision
            )
        return self

    def content_hash(self) -> str:
        """Fast 128-bit xxHash3 normalized content fingerprint."""
        normalized = " ".join(self.text.lower().split())
        return xxhash.xxh3_128_hexdigest(normalized.encode("utf-8"))


def estimate_tokens(text: str) -> int:
    """Fast, deterministic token estimate (~4 chars / token for English prose)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def parse_token_budget(value: str | int) -> int:
    """Parse presets ('10b', '50b', '1b', 'mini') or integer strings ('25000000000')."""
    if isinstance(value, int):
        return value
    key = value.strip().lower()
    if key in BUDGET_PRESETS:
        return BUDGET_PRESETS[key]
    if key.endswith("b"):
        return int(float(key[:-1]) * 1_000_000_000)
    if key.endswith("m"):
        return int(float(key[:-1]) * 1_000_000)
    if key.endswith("k"):
        return int(float(key[:-1]) * 1_000)
    return int(key)


def default_yearly_token_budgets(total_budget: int = DEFAULT_MAX_TOKENS) -> dict[int, int]:
    """Allocate a 10B/50B token budget across 1980-2026 reflecting historical digital volume.

    - 1980-2000 (Base Era, 21 years): 28% of budget
    - 2001-2007 (Early Web, 7 years): 17% of budget
    - 2008-2026 (Modern Web, 19 years): 55% of budget
    """
    budgets: dict[int, int] = {}
    base_years = list(range(1980, 2001))
    early_years = list(range(2001, 2008))
    modern_years = list(range(2008, 2027))

    base_total = int(total_budget * 0.28)
    early_total = int(total_budget * 0.17)
    modern_total = total_budget - base_total - early_total

    for y in base_years:
        budgets[y] = base_total // len(base_years)
    for y in early_years:
        budgets[y] = early_total // len(early_years)
    for y in modern_years:
        budgets[y] = modern_total // len(modern_years)
    return budgets
