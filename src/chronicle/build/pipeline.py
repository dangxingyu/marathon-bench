"""Streaming O(single-year) RAM causal pipeline v2: hygiene, URL+exact+16x4 MinHash+paragraph dedup, clustering & sharding."""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import xxhash

from .clustering import cluster_year_documents
from .connectors import iter_raw_for_year
from .dedup import CausalDeduplicator, ParagraphBoilerplateStripper
from .hygiene import (
    DIRTY_ARTIFACT_RE,
    QUALITY_PRESETS,
    audit_and_clean_document,
    canonicalize_url,
    extract_clean_title,
)
from .quality_scorer import CausalQualityClassifier
from .schema import (
    ANCHOR_END,
    BASE_ERA_START,
    DEFAULT_DOMAIN_CAPS,
    DEFAULT_MAX_TOKENS,
    Document,
    default_yearly_token_budgets,
    estimate_tokens,
)

PARQUET_SCHEMA = pa.schema(
    [
        ("doc_id", pa.string()),
        ("year", pa.int32()),
        ("timestamp", pa.string()),
        ("source", pa.string()),
        ("domain", pa.string()),
        ("title", pa.string()),
        ("text", pa.string()),
        ("url", pa.string()),
        ("causal_proof", pa.string()),
        ("token_count", pa.int64()),
        ("quality_score", pa.float32()),
        ("language", pa.string()),
        ("split", pa.string()),
        ("topic_cluster", pa.string()),
        ("time_precision", pa.string()),
        ("available_after_epoch", pa.int64()),
    ]
)


@dataclass
class BuildStats:
    total_input_docs: int = 0
    kept_docs: int = 0
    leakage_dropped_docs: int = 0
    quality_dropped_docs: int = 0
    url_dedup_dropped_docs: int = 0
    exact_dedup_dropped_docs: int = 0
    near_dedup_dropped_docs: int = 0
    budget_dropped_docs: int = 0
    domain_cap_dropped_docs: int = 0
    stripped_boilerplate_paragraphs: int = 0
    total_tokens: int = 0
    elapsed_sec: float = 0.0
    drop_reasons: dict[str, int] = field(default_factory=dict)
    repost_lag_years: dict[int, int] = field(default_factory=dict)
    per_year: dict[int, dict[str, object]] = field(default_factory=dict)

    @property
    def dedup_dropped_docs(self) -> int:
        return self.url_dedup_dropped_docs + self.exact_dedup_dropped_docs + self.near_dedup_dropped_docs


def assign_split(doc: Document, eval_ratio: float = 0.15) -> str:
    """Group-aware deterministic split (hashes canonical URL or title/doc_id to prevent train/eval leakage)."""
    canon = canonicalize_url(doc.url)
    # Use canonical host+path (excluding demo synthetic URLs which are unique per doc) or doc_id
    group_key = canon if (canon and "chronicle.local" not in canon) else doc.doc_id
    bucket = xxhash.xxh32_intdigest(group_key.encode("utf-8")) / 0xFFFFFFFF
    return "eval" if bucket < eval_ratio else "train"


def _select_with_domain_balance(
    candidates: list[tuple[Document, tuple]],
    year_budget: int,
    domain_caps: dict[str, float] | None,
) -> tuple[list[tuple[Document, tuple]], int, int]:
    """Select highest-quality docs within `year_budget` using hash tie-breaking (avoids January bias)."""
    if not candidates:
        return [], 0, 0

    ordered = sorted(
        candidates,
        key=lambda item: (-item[0].quality_score, xxhash.xxh32_intdigest(item[0].doc_id.encode("utf-8"))),
    )
    if domain_caps is None:
        selected: list[tuple[Document, tuple]] = []
        used = 0
        dropped = 0
        for pair in ordered:
            d = pair[0]
            if used + d.token_count > year_budget and selected:
                dropped += 1
                continue
            selected.append(pair)
            used += d.token_count
        return selected, dropped, 0

    selected = []
    overflow: list[tuple[Document, tuple]] = []
    used_total = 0
    used_by_domain: dict[str, int] = defaultdict(int)

    for pair in ordered:
        d = pair[0]
        dom_cap = int(year_budget * domain_caps.get(d.domain.value, 0.25))
        if used_total + d.token_count <= year_budget and (
            used_by_domain[d.domain.value] + d.token_count <= dom_cap or used_by_domain[d.domain.value] == 0
        ):
            selected.append(pair)
            used_total += d.token_count
            used_by_domain[d.domain.value] += d.token_count
        else:
            overflow.append(pair)

    budget_dropped = 0
    for pair in overflow:
        d = pair[0]
        if used_total + d.token_count <= year_budget:
            selected.append(pair)
            used_total += d.token_count
        else:
            budget_dropped += 1
    return selected, budget_dropped, 0


def build_causal_archive(
    data_dir: Path,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    eval_ratio: float = 0.15,
    enable_near_dedup: bool = True,
    enable_paragraph_dedup: bool = True,
    enable_leakage_filter: bool = True,
    enable_quality_filter: bool = True,
    quality_preset: str = "standard",
    min_quality_score: float | None = None,
    min_edu_score: float | None = None,
    require_english: bool | None = None,
    causal_scorer_path: Path | None = None,
    redact_pii: bool = False,
    enable_domain_balance: bool = True,
    max_clusters_per_year: int = 8,
    max_docs_per_shard: int = 50_000,
) -> BuildStats:
    """Streaming O(single-year) RAM causal builder v3 for 10B-50B ultra-clean archives (1980 -> 2026).

    Key guarantees:
      - Deep v3 CSS/JS/HTML/OCR/nav line purification + clean title sanitization.
      - Quality presets (`standard` | `high` | `strict`) + Gopher/FineWeb/C4/zlib entropy + educational density.
      - Optional strictly causal Base-Era-Only DCLM quality classifier (`causal_scorer_path`).
      - Two-phase dedup commit: budget-dropped docs NEVER poison the cross-year index.
    """
    if quality_preset not in QUALITY_PRESETS:
        raise ValueError(f"Unknown quality_preset={quality_preset!r}. Choose from: {list(QUALITY_PRESETS)}")
    causal_classifier = CausalQualityClassifier.load(causal_scorer_path) if causal_scorer_path else None
    t0 = time.monotonic()
    raw_dir = data_dir / "raw"
    shards_dir = data_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    stats = BuildStats()
    reason_counts: Counter[str] = Counter()
    yearly_budgets = default_yearly_token_budgets(max_tokens)
    deduper = CausalDeduplicator(enable_near_dedup=enable_near_dedup)
    para_stripper = ParagraphBoilerplateStripper() if enable_paragraph_dedup else None
    seen_doc_ids: set[str] = set()

    # Strictly ascending chronological pass: 1980 -> 2026, loading ONLY one year at a time
    for year in range(BASE_ERA_START, ANCHOR_END + 1):
        year_docs = list(iter_raw_for_year(raw_dir, year))
        if not year_docs:
            continue
        stats.total_input_docs += len(year_docs)
        year_docs.sort(key=lambda d: (d.timestamp, d.doc_id))

        # Local within-year deduper so duplicates inside the same year don't both enter budget selection
        within_year_dedup = CausalDeduplicator(enable_near_dedup=enable_near_dedup)
        within_year_ids: set[str] = set()
        passed_year: list[tuple[Document, tuple]] = []

        for doc in year_docs:
            if doc.doc_id in seen_doc_ids or doc.doc_id in within_year_ids:
                reason_counts["dedup:doc_id"] += 1
                stats.exact_dedup_dropped_docs += 1
                continue
            # Stage 1: Deep CSS/OCR/nav cleanup, causal leakage check, language ID & FineWeb/Gopher/Edu quality gate
            hygiene = audit_and_clean_document(
                doc,
                check_leakage=enable_leakage_filter,
                check_quality=enable_quality_filter,
                redact_pii=redact_pii,
                require_english=require_english,
                quality_preset=quality_preset,
                min_quality_score=min_quality_score,
                min_edu_score=min_edu_score,
                causal_classifier=causal_classifier,
            )
            if not hygiene.passed:
                reason = hygiene.reason or "hygiene:failed"
                reason_counts[reason] += 1
                if reason.startswith("leakage:"):
                    stats.leakage_dropped_docs += 1
                else:
                    stats.quality_dropped_docs += 1
                continue

            cleaned_text = hygiene.cleaned_text
            if para_stripper is not None:
                cleaned_text = para_stripper.clean_paragraphs(cleaned_text)

            doc.text = cleaned_text
            if doc.title:
                doc.title = extract_clean_title(doc.title, fallback=extract_clean_title(cleaned_text, fallback=doc.doc_id))
            else:
                doc.title = extract_clean_title(cleaned_text, fallback=doc.doc_id)
            if enable_quality_filter and (
                DIRTY_ARTIFACT_RE.search(doc.text) or DIRTY_ARTIFACT_RE.search(doc.title)
            ):
                stats.quality_dropped_docs += 1
                reason_counts["quality:residual_web_artifact"] += 1
                continue
            doc.quality_score = hygiene.quality_score
            doc.language = hygiene.detected_language
            doc.token_count = estimate_tokens(doc.text)

            # Stage 2: Check against PAST committed years AND within-year candidates (no global commit yet!)
            prep = deduper.prepare(doc.text, url=doc.url)
            dedup_hit = deduper.is_duplicate(*prep, year=year) or within_year_dedup.is_duplicate(*prep, year=year)
            if dedup_hit is not None:
                reason_counts[f"dedup:{dedup_hit}"] += 1
                if dedup_hit == "url":
                    stats.url_dedup_dropped_docs += 1
                elif dedup_hit == "exact":
                    stats.exact_dedup_dropped_docs += 1
                else:
                    stats.near_dedup_dropped_docs += 1
                continue

            within_year_dedup.commit(*prep, year=year)
            within_year_ids.add(doc.doc_id)
            passed_year.append((doc, prep))

        if not passed_year:
            continue

        # Stage 3: Quality-prioritized, domain-balanced selection (hash tie-breaking)
        year_budget = yearly_budgets.get(year, max_tokens // 47)
        selected_pairs, b_drop, d_drop = _select_with_domain_balance(
            passed_year,
            year_budget=year_budget,
            domain_caps=DEFAULT_DOMAIN_CAPS if enable_domain_balance else None,
        )
        stats.budget_dropped_docs += b_drop
        stats.domain_cap_dropped_docs += d_drop
        if b_drop:
            reason_counts["budget:year_cap"] += b_drop

        if not selected_pairs:
            continue

        # Commit ONLY actually kept documents to the global cross-year deduper & paragraph stripper!
        kept_for_year: list[Document] = []
        for d, prep in selected_pairs:
            deduper.commit(*prep, year=year)
            seen_doc_ids.add(d.doc_id)
            if para_stripper is not None:
                para_stripper.commit(d.text)
            d.split = assign_split(d, eval_ratio=eval_ratio)
            kept_for_year.append(d)

        if len(kept_for_year) >= 2:
            if not any(d.split == "eval" for d in kept_for_year):
                kept_for_year[-1].split = "eval"
            if not any(d.split == "train" for d in kept_for_year):
                kept_for_year[0].split = "train"

        # Stage 4: Year-level TF-IDF clustering
        cluster_summary = cluster_year_documents(kept_for_year, max_clusters=max_clusters_per_year)

        # Stage 5: Multi-part Zstd Parquet sharding
        year_dir = shards_dir / f"year={year}"
        if year_dir.exists():
            for old_pq in year_dir.glob("*.parquet"):
                old_pq.unlink()
        year_dir.mkdir(parents=True, exist_ok=True)

        train_docs = [d for d in kept_for_year if d.split == "train"]
        eval_docs = [d for d in kept_for_year if d.split == "eval"]

        _write_sharded_parquet(train_docs, year_dir, "train", max_docs_per_shard=max_docs_per_shard)
        _write_sharded_parquet(eval_docs, year_dir, "eval", max_docs_per_shard=max_docs_per_shard)

        year_tokens = sum(d.token_count for d in kept_for_year)
        avg_q = round(sum(d.quality_score for d in kept_for_year) / len(kept_for_year), 4)
        stats.kept_docs += len(kept_for_year)
        stats.total_tokens += year_tokens
        stats.per_year[year] = {
            "total_docs": len(kept_for_year),
            "train_docs": len(train_docs),
            "eval_docs": len(eval_docs),
            "tokens": year_tokens,
            "avg_quality_score": avg_q,
            "languages": dict(Counter(d.language for d in kept_for_year)),
            "domains": dict(Counter(d.domain.value for d in kept_for_year)),
            "sources": dict(Counter(d.source for d in kept_for_year)),
            "topic_clusters": cluster_summary,
        }

    stats.elapsed_sec = round(time.monotonic() - t0, 4)
    stats.stripped_boilerplate_paragraphs = para_stripper.stripped_paragraphs if para_stripper else 0
    stats.drop_reasons = dict(reason_counts.most_common())
    stats.repost_lag_years = {int(k): int(v) for k, v in sorted(deduper.repost_lag_years.items())}

    manifest = {
        "schema_version": "0.5.1",
        "quality_preset": quality_preset,
        "max_tokens": max_tokens,
        "total_input_docs": stats.total_input_docs,
        "kept_docs": stats.kept_docs,
        "leakage_dropped_docs": stats.leakage_dropped_docs,
        "quality_dropped_docs": stats.quality_dropped_docs,
        "url_dedup_dropped_docs": stats.url_dedup_dropped_docs,
        "exact_dedup_dropped_docs": stats.exact_dedup_dropped_docs,
        "near_dedup_dropped_docs": stats.near_dedup_dropped_docs,
        "budget_dropped_docs": stats.budget_dropped_docs,
        "stripped_boilerplate_paragraphs": stats.stripped_boilerplate_paragraphs,
        "drop_reasons": stats.drop_reasons,
        "repost_lag_years": {str(k): v for k, v in stats.repost_lag_years.items()},
        "total_tokens": stats.total_tokens,
        "elapsed_sec": stats.elapsed_sec,
        "years_available": sorted(stats.per_year.keys()),
        "per_year": {str(k): v for k, v in sorted(stats.per_year.items())},
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return stats


def _write_parquet(docs: list[Document], path: Path) -> None:
    rows = {
        "doc_id": [d.doc_id for d in docs],
        "year": [d.year for d in docs],
        "timestamp": [d.timestamp for d in docs],
        "source": [d.source for d in docs],
        "domain": [d.domain.value for d in docs],
        "title": [d.title for d in docs],
        "text": [d.text for d in docs],
        "url": [d.url for d in docs],
        "causal_proof": [d.causal_proof for d in docs],
        "token_count": [d.token_count for d in docs],
        "quality_score": [d.quality_score for d in docs],
        "language": [d.language for d in docs],
        "split": [d.split for d in docs],
        "topic_cluster": [d.topic_cluster for d in docs],
        "time_precision": [d.time_precision for d in docs],
        "available_after_epoch": [d.available_after_epoch for d in docs],
    }
    table = pa.table(rows, schema=PARQUET_SCHEMA)
    pq.write_table(table, path, compression="zstd")


def _write_sharded_parquet(docs: list[Document], year_dir: Path, split: str, max_docs_per_shard: int) -> None:
    if not docs:
        _write_parquet([], year_dir / f"{split}-00000.parquet")
        return
    for shard_idx, start in enumerate(range(0, len(docs), max_docs_per_shard)):
        chunk = docs[start : start + max_docs_per_shard]
        _write_parquet(chunk, year_dir / f"{split}-{shard_idx:05d}.parquet")


def load_year_split(data_dir: Path, year: int, split: str = "train") -> list[Document]:
    year_dir = data_dir / "shards" / f"year={year}"
    if not year_dir.exists():
        return []
    shard_paths = sorted(year_dir.glob(f"{split}-*.parquet"))
    legacy = year_dir / f"{split}.parquet"
    if not shard_paths and legacy.exists():
        shard_paths = [legacy]
    docs: list[Document] = []
    for path in shard_paths:
        table = pq.read_table(path)
        docs.extend(Document.model_validate(row) for row in table.to_pylist())
    return docs
