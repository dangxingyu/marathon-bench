"""Training-ready exporters: JSONL.zst, nanoGPT-compatible binary token shards (.bin), and HF Dataset Cards."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import zstandard as zstd

from .pipeline import load_year_split
from .schema import ANCHOR_END, BASE_ERA_START

# Binary shard header: magic (4 bytes) + version (uint32) + token_count (uint64) + vocab_size (uint32)
BIN_MAGIC = b"CLTM"
BIN_VERSION = 1


def export_jsonl_zst(data_dir: Path, out_dir: Path) -> dict[str, int]:
    """Export year-partitioned Parquet shards into zstd-compressed JSONL files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    total_docs = 0
    total_files = 0
    cctx = zstd.ZstdCompressor(level=3)

    for year in range(BASE_ERA_START, ANCHOR_END + 1):
        for split in ("train", "eval"):
            docs = load_year_split(data_dir, year, split)
            if not docs:
                continue
            target = out_dir / f"year={year}" / f"{split}.jsonl.zst"
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("wb") as fh:
                with cctx.stream_writer(fh, closefd=False) as w:
                    for d in docs:
                        w.write((d.model_dump_json() + "\n").encode("utf-8"))
                        total_docs += 1
            total_files += 1
    return {"files": total_files, "docs": total_docs}


def export_binary_shards(data_dir: Path, out_dir: Path, tokenizer: str = "byte") -> dict[str, int]:
    """Export year-partitioned uint16 binary token shards compatible with nanoGPT / CL-Speedrun trainers.

    Supports:
    - `byte` (zero-dependency UTF-8 byte-level tokenization, vocab=257, EOT=256)
    - `gpt2` (if `tiktoken` is installed, vocab=50257, EOT=50256 — non-causal debug only)
    - Path to a Base-Era-Only `CausalBPETokenizer` JSON file (strictly causal + exact byte-length table!)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    enc = None
    causal_bpe = None
    token_byte_lengths: list[int] | None = None

    if tokenizer == "byte":
        vocab_size = 257
        eot_id = 256
        token_byte_lengths = [1] * 256 + [0]
    elif tokenizer == "gpt2":
        try:
            import tiktoken  # type: ignore

            enc = tiktoken.get_encoding("gpt2")
            vocab_size = 50257
            eot_id = 50256
        except ImportError as e:
            raise RuntimeError("Install `tiktoken` to export with tokenizer='gpt2', or use tokenizer='byte'.") from e
    else:
        from .tokenizer import CausalBPETokenizer

        tok_path = Path(tokenizer)
        if not tok_path.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")
        causal_bpe = CausalBPETokenizer.load(tok_path)
        vocab_size = causal_bpe.vocab_size
        eot_id = causal_bpe.EOT_ID
        token_byte_lengths = causal_bpe.token_byte_lengths()

    total_tokens = 0
    total_utf8_bytes = 0
    total_files = 0

    for year in range(BASE_ERA_START, ANCHOR_END + 1):
        for split in ("train", "eval"):
            docs = load_year_split(data_dir, year, split)
            if not docs:
                continue
            chunks: list[np.ndarray] = []
            for d in docs:
                total_utf8_bytes += len(d.text.encode("utf-8"))
                if causal_bpe is not None:
                    ids = causal_bpe.encode(d.text)
                    ids.append(eot_id)
                    arr = np.array(ids, dtype=np.uint16)
                elif enc is not None:
                    ids = enc.encode_ordinary(d.text)
                    ids.append(eot_id)
                    arr = np.array(ids, dtype=np.uint16)
                else:
                    raw_bytes = np.frombuffer(d.text.encode("utf-8"), dtype=np.uint8).astype(np.uint16)
                    arr = np.concatenate([raw_bytes, np.array([eot_id], dtype=np.uint16)])
                chunks.append(arr)
            all_tokens = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint16)
            target = out_dir / f"year={year}" / f"{split}.bin"
            target.parent.mkdir(parents=True, exist_ok=True)
            header = struct.pack("<4sIQI", BIN_MAGIC, BIN_VERSION, int(all_tokens.size), vocab_size)
            with target.open("wb") as fh:
                fh.write(header)
                fh.write(all_tokens.tobytes())
            total_tokens += int(all_tokens.size)
            total_files += 1

    # Write tokenizer metadata sidecar so `train_cl_gpt.py` computes exact tokenizer-invariant BPB
    meta = {
        "tokenizer": "byte" if tokenizer == "byte" else ("gpt2" if tokenizer == "gpt2" else Path(tokenizer).name),
        "vocab_size": vocab_size,
        "eot_id": eot_id,
        "total_tokens": total_tokens,
        "total_utf8_bytes": total_utf8_bytes,
        "bytes_per_token": round(total_utf8_bytes / max(1, total_tokens), 6),
        "token_byte_lengths": token_byte_lengths,
    }
    (out_dir / "tokenizer_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {"files": total_files, "tokens": total_tokens, "utf8_bytes": total_utf8_bytes, "vocab_size": vocab_size}


def export_hf_dataset_card(data_dir: Path, out_path: Path | None = None) -> Path:
    """Generate a Hugging Face Hub-ready Dataset Card (`README.md`) from `manifest.json`."""
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}. Run `chronicle build` first.")
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    target = out_path or (data_dir / "README.md")

    years = m.get("years_available", [])
    year_span = f"{years[0]}–{years[-1]}" if years else "1980–2026"
    card = f"""---
license: odc-by
task_categories:
  - text-generation
language:
  - en
tags:
  - continual-learning
  - continual-pretraining
  - chronological
  - pretraining
pretty_name: Chronicle Chronological Archive ({year_span})
---

# Chronicle Archive ({year_span})

Strictly causal, year-partitioned historical internet archive built with **Chronicle v{m.get('schema_version', '0.2.0')}**.

## Dataset Summary

- **Year Span**: {year_span} ({len(years)} years)
- **Total Kept Documents**: {m.get('kept_docs', 0):,} (from {m.get('total_input_docs', 0):,} raw)
- **Total Tokens**: {m.get('total_tokens', 0):,} (ceiling: {m.get('max_tokens', 0):,})
- **Temporal Leakage Dropped**: {m.get('leakage_dropped_docs', 0):,}
- **Quality Filtered**: {m.get('quality_dropped_docs', 0):,}
- **Causal Dedup Dropped**: {m.get('exact_dedup_dropped_docs', 0):,} exact + {m.get('near_dedup_dropped_docs', 0):,} near (MinHash LSH)

## Directory Layout

```
shards/
  year=1980/
    train-00000.parquet
    eval-00000.parquet
  ...
  year=2026/
    train-00000.parquet
    eval-00000.parquet
```

## Causal Guarantees

1. Every document carries explicit `causal_proof` provenance tying its content to `year`.
2. Retroactive metadata stamps (`© YYYY`, `Updated: YYYY`) and anachronisms are automatically filtered.
3. Deduplication runs strictly chronologically (`1980 → 2026`), always keeping the **earliest** historical appearance.
"""
    target.write_text(card, encoding="utf-8")
    return target
