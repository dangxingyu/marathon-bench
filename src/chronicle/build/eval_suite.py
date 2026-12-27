"""Causal Temporal Evaluation Pack Builder: stratified retention & temporal continuation probes."""

from __future__ import annotations

import json
from pathlib import Path

from .pipeline import load_year_split
from .schema import ANCHOR_END, BASE_ERA_START


def build_temporal_eval_pack(
    data_dir: Path,
    out_path: Path | None = None,
    max_per_year: int = 20,
    prefix_chars: int = 240,
    target_chars: int = 180,
) -> dict[str, int]:
    """Generate a deterministic, causally sealed evaluation pack from `eval` Parquet shards.

    Each item provides:
    - `doc_id`, `year`, `timestamp`, `time_precision`, `available_after_epoch`, `domain`, `topic_cluster`
    - `prefix`: opening context from a held-out year-t document
    - `target`: held-out continuation (for temporal cloze / log-likelihood / BPB probing)
    """
    target_file = out_path or (data_dir / "eval_pack.jsonl")
    target_file.parent.mkdir(parents=True, exist_ok=True)
    total_items = 0
    years_covered = 0

    with target_file.open("w", encoding="utf-8") as fh:
        for year in range(BASE_ERA_START, ANCHOR_END + 1):
            eval_docs = load_year_split(data_dir, year, "eval")
            if not eval_docs:
                continue
            # Sort by quality_score descending, then doc_id for determinism
            eval_docs.sort(key=lambda d: (-d.quality_score, d.doc_id))
            year_added = 0
            for d in eval_docs:
                if year_added >= max_per_year:
                    break
                text = d.text.strip()
                if len(text) < 80:
                    continue
                split_at = min(prefix_chars, max(40, len(text) // 2))
                # Snap to nearest word boundary
                space_pos = text.find(" ", split_at)
                if 0 < space_pos < len(text) - 20:
                    split_at = space_pos
                prefix = text[:split_at].strip()
                continuation = text[split_at : split_at + target_chars].strip()
                if len(continuation) < 20:
                    continue
                record = {
                    "doc_id": d.doc_id,
                    "year": d.year,
                    "timestamp": d.timestamp,
                    "time_precision": d.time_precision,
                    "available_after_epoch": d.available_after_epoch,
                    "domain": d.domain.value,
                    "topic_cluster": d.topic_cluster,
                    "causal_proof": d.causal_proof,
                    "prefix": prefix,
                    "target": continuation,
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                year_added += 1
                total_items += 1
            if year_added > 0:
                years_covered += 1

    return {"items": total_items, "years": years_covered, "path": str(target_file)}
