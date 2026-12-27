"""Declarative YAML recipe loader & executor for reproducible 10B / 50B Chronicle builds."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from .connectors import get_connector
from .index import TimeGatedIndex
from .pipeline import BuildStats, build_causal_archive
from .schema import ANCHOR_END, BASE_ERA_START, parse_token_budget


class SourceRecipe(BaseModel):
    connector: str
    start_year: int = BASE_ERA_START
    end_year: int = ANCHOR_END
    per_year: int = 20
    max_tokens_per_year: int | None = None


class HarvestRecipe(BaseModel):
    name: str
    description: str = ""
    total_token_budget: str | int = "10b"
    workers: int = 4
    eval_ratio: float = 0.15
    redact_pii: bool = False
    quality_preset: str = "high"
    min_quality_score: float | None = None
    min_edu_score: float | None = None
    enable_near_dedup: bool = True
    enable_paragraph_dedup: bool = True
    require_english: bool | None = None
    enable_domain_balance: bool = True
    sources: list[SourceRecipe] = Field(default_factory=list)


def load_recipe(path: Path) -> HarvestRecipe:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return HarvestRecipe.model_validate(data)


def run_recipe(
    recipe: HarvestRecipe,
    out_dir: Path,
    resume: bool = True,
    build_after: bool = True,
) -> dict[str, Any]:
    """Execute a full declarative multi-source harvest recipe + causal build + FTS5 index."""
    source_results: dict[str, dict[str, Any]] = {}

    def _exec_source(src: SourceRecipe) -> tuple[str, int, int, str | None]:
        conn = get_connector(src.connector)
        try:
            docs, toks = conn.harvest(
                out_dir=out_dir,
                start_year=src.start_year,
                end_year=src.end_year,
                per_year=src.per_year,
                max_tokens_per_year=src.max_tokens_per_year,
                resume=resume,
            )
            return src.connector, docs, toks, None
        except Exception as e:
            return src.connector, 0, 0, str(e)

    with ThreadPoolExecutor(max_workers=min(recipe.workers, max(1, len(recipe.sources)))) as pool:
        futures = [pool.submit(_exec_source, s) for s in recipe.sources]
        for fut in as_completed(futures):
            name, docs, toks, err = fut.result()
            source_results[name] = {"docs": docs, "tokens": toks, "error": err}

    build_stats: BuildStats | None = None
    indexed = 0
    if build_after:
        budget = parse_token_budget(recipe.total_token_budget)
        build_stats = build_causal_archive(
            data_dir=out_dir,
            max_tokens=budget,
            eval_ratio=recipe.eval_ratio,
            enable_near_dedup=recipe.enable_near_dedup,
            enable_paragraph_dedup=recipe.enable_paragraph_dedup,
            quality_preset=recipe.quality_preset,
            min_quality_score=recipe.min_quality_score,
            min_edu_score=recipe.min_edu_score,
            require_english=recipe.require_english,
            redact_pii=recipe.redact_pii,
            enable_domain_balance=recipe.enable_domain_balance,
        )
        indexed = TimeGatedIndex(out_dir / "index.sqlite").build_from_shards(out_dir)

    return {
        "recipe": recipe.name,
        "sources": source_results,
        "build_stats": build_stats,
        "indexed_docs": indexed,
    }
