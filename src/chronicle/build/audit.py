"""Archive Quality & Zero-Contamination Auditor (`chronicle audit`): verifies cleanliness, quality quantiles & causal purity."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .hygiene import DIRTY_ARTIFACT_RE, canonicalize_url, compute_compression_ratio, detect_temporal_leakage
from .pipeline import load_year_split
from .quality_scorer import score_educational_quality
from .schema import ANCHOR_END, BASE_ERA_START, Document
from .temporal import year_end_epoch

def audit_built_archive(data_dir: Path, sample_worst: int = 5) -> dict[str, Any]:
    """Run a full cleanliness, quality-distribution & zero-contamination audit over built shards."""
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    all_scores: list[float] = []
    all_edu: list[float] = []
    all_comp: list[float] = []
    source_scores: dict[str, list[float]] = defaultdict(list)
    year_scores: dict[int, list[float]] = defaultdict(list)
    seen_doc_ids: set[str] = set()
    train_urls: set[str] = set()
    eval_urls: set[str] = set()

    violations: dict[str, int] = Counter()
    lowest_docs: list[tuple[float, int, str, str, str]] = []
    total_docs = 0
    total_tokens = 0

    for year in range(BASE_ERA_START, ANCHOR_END + 1):
        for split in ("train", "eval"):
            docs: list[Document] = load_year_split(data_dir, year, split)
            for d in docs:
                total_docs += 1
                total_tokens += d.token_count
                all_scores.append(d.quality_score)
                edu = score_educational_quality(d.text, d.domain)
                comp = compute_compression_ratio(d.text)
                all_edu.append(edu)
                all_comp.append(comp)
                source_scores[d.source].append(d.quality_score)
                year_scores[year].append(d.quality_score)

                if d.doc_id in seen_doc_ids:
                    violations["duplicate_doc_id"] += 1
                seen_doc_ids.add(d.doc_id)

                canon = canonicalize_url(d.url)
                if canon and "chronicle.local" not in canon:
                    if split == "train":
                        train_urls.add(canon)
                    else:
                        eval_urls.add(canon)

                if d.available_after_epoch > year_end_epoch(year):
                    violations["future_available_after_epoch"] += 1

                if detect_temporal_leakage(d.text, year, timestamp=d.timestamp, available_after_epoch=d.available_after_epoch):
                    violations["temporal_leakage"] += 1

                if DIRTY_ARTIFACT_RE.search(d.text) or DIRTY_ARTIFACT_RE.search(d.title):
                    violations["dirty_css_or_js_artifact"] += 1

                snippet = " ".join(d.text[:160].split())
                lowest_docs.append((d.quality_score, year, d.source, d.title[:60], snippet))

    url_overlap = len(train_urls & eval_urls)
    if url_overlap:
        violations["train_eval_url_overlap"] = url_overlap

    lowest_docs.sort(key=lambda x: x[0])

    def _quantiles(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"mean": 0.0, "p10": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p90": 0.0}
        arr = np.array(vals, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 4),
            "p10": round(float(np.percentile(arr, 10)), 4),
            "p25": round(float(np.percentile(arr, 25)), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p75": round(float(np.percentile(arr, 75)), 4),
            "p90": round(float(np.percentile(arr, 90)), 4),
        }

    per_source_summary = {
        src: {"docs": len(sc), "mean_quality": round(float(np.mean(sc)), 4)}
        for src, sc in sorted(source_scores.items(), key=lambda kv: float(np.mean(kv[1])), reverse=True)
    }

    return {
        "passed_canary": sum(violations.values()) == 0,
        "total_docs": total_docs,
        "total_tokens": total_tokens,
        "quality_quantiles": _quantiles(all_scores),
        "edu_quantiles": _quantiles(all_edu),
        "compression_quantiles": _quantiles(all_comp),
        "violations": dict(violations),
        "drop_reasons": manifest.get("drop_reasons", {}),
        "per_source": per_source_summary,
        "lowest_kept_samples": [
            {"quality_score": s, "year": y, "source": src, "title": t, "snippet": sn}
            for s, y, src, t, sn in lowest_docs[:sample_worst]
        ],
    }
