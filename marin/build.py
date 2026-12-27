"""Merge a frozen set of CPU harvests, audit and stage the annual archive."""

import json
import struct
import sys
from pathlib import Path

from chronicle.build.audit import audit_built_archive
from chronicle.build.connectors.base import iter_raw_for_year, write_raw_jsonl
from chronicle.build.export import export_binary_shards
from chronicle.build.index import TimeGatedIndex
from chronicle.build.pipeline import build_causal_archive, load_year_split, _write_parquet
from chronicle.build.quality_scorer import train_causal_classifier_from_base_era
from chronicle.build.tokenizer import CausalBPETokenizer
from store import digest, pack, read, snapshot, stage, upload, write

YEARS = range(1980, 2027)
BASE = range(1980, 2001)
OPTIONS = dict(
    max_tokens=100_000_000,
    eval_ratio=0.10,
    quality_preset="high",
    min_quality_score=0.75,
    redact_pii=True,
)


def annual_source(name, year):
    # No retrospective votes, cross-track comments or forecast-era spill into Base.
    if name.startswith("hn"):
        return year == 2026
    return name in {"uspto", "ecb_speeches", "rfc", "federal_register", "hf_fineweb"}


def report(folder, prefix, label):
    rep = audit_built_archive(folder, sample_worst=20)
    write(f"{prefix}/{label}.json", rep)
    print(label, {k: v for k, v in rep.items() if k != "lowest_kept_samples"})
    if not rep["passed_canary"] or rep["quality_quantiles"]["p50"] < 0.72:
        raise ValueError("archive failed audit")
    return rep


def fit_scorer(folder, prefix):
    # Initial high-quality build on a bounded base-only sample in a fresh tree.
    pilot = Path("pilot")
    for year in BASE:
        counts = {}
        selected = []
        for doc in iter_raw_for_year(folder / "raw", year):
            counts[doc.source] = counts.get(doc.source, 0) + 1
            if counts[doc.source] <= 40:
                selected.append(doc)
        write_raw_jsonl(selected, pilot / "raw" / f"year={year}" / "sample.jsonl.zst")
    build_causal_archive(pilot, **OPTIONS)
    report(pilot, prefix, "pilot")
    docs = [d for y in BASE for d in load_year_split(pilot, y)]
    scorer = train_causal_classifier_from_base_era(docs)
    if max(scorer.trained_years) > 2000:
        raise ValueError("scorer cutoff")
    path = folder / "causal_scorer.json"
    scorer.save(path)
    print("Scorer", len(docs), scorer.trained_years)
    return path


def validate(folder):
    counts = {}
    for year in YEARS:
        counts[year] = {}
        for split in ("train", "eval"):
            f = folder / f"year={year}" / f"{split}.bin"
            with f.open("rb") as h:
                magic, version, n, vocab = struct.unpack("<4sIQI", h.read(20))
            counts[year][split] = n
            if (
                (magic, version, vocab) != (b"CLTM", 1, 4096)
                or f.stat().st_size != 20 + 2 * n
                or n < 1026
            ):
                raise ValueError(f"invalid shard {f} {n} tokens")
    return counts


def main(prefix, *inputs):
    if read(prefix + "/complete.json"):
        return
    items = read(prefix + "/inputs.json")
    if not items:
        items = snapshot(inputs, annual_source)
        if {i["year"] for i in items} != set(YEARS):
            raise ValueError("missing annual inputs")
        write(prefix + "/inputs.json", items)
    folder = Path("annual")
    print("Inputs", len(items), sum(i["docs"] for i in items))
    stage(items, folder / "raw")
    scorer = fit_scorer(folder, prefix)
    print("Building annual")
    stats = build_causal_archive(folder, causal_scorer_path=scorer, **OPTIONS)
    write(prefix + "/manifest.json", json.loads((folder / "manifest.json").read_text()))
    if stats.total_input_docs != sum(i["docs"] for i in items):
        raise ValueError("staged document count mismatch")
    rep = report(folder, prefix, "audit")
    if set(stats.per_year) != set(YEARS) or rep["total_docs"] != stats.kept_docs:
        raise ValueError("missing documents")
    # Preserve quality-ranked train order. Use chronological eval for dynamic scoring.
    for year in YEARS:
        paths = list((folder / "shards" / f"year={year}").glob("eval-*.parquet"))
        if len(paths) != 1:
            raise ValueError("expected one eval shard")
        docs = load_year_split(folder, year, "eval")
        docs.sort(key=lambda d: (d.available_after_epoch, d.doc_id))
        _write_parquet(docs, paths[0])
    indexed = TimeGatedIndex(folder / "index.sqlite").build_from_shards(folder)
    if indexed != stats.kept_docs:
        raise ValueError("index coverage mismatch")
    print("Indexed", indexed, "fitting BPE")
    texts = ["\n".join(d.text for d in load_year_split(folder, year))[:32000] for year in BASE]
    tok = CausalBPETokenizer.train_from_texts(texts, 4096, list(BASE))
    vocab = folder / "causal_bpe.json"
    tok.save(vocab)
    print("BPE", tok.vocab_size, "exporting")
    bins = folder / "bin"
    result = export_binary_shards(folder, bins, str(vocab))
    print("Export", result)
    counts = validate(bins)
    write(
        prefix + "/complete.json",
        dict(
            revision=Path("revision").read_text().strip(),
            lock=digest("uv.lock"),
            options=OPTIONS,
            counts=counts,
            export=result,
            scorer=upload(scorer, prefix + "/causal_scorer.json"),
            tokenizer=upload(vocab, prefix + "/causal_bpe.json"),
            index=upload(folder / "index.sqlite", prefix + "/index.sqlite"),
            shards=pack(folder / "shards", prefix + "/shards.tar"),
            bins=pack(bins, prefix + "/bin.tar"),
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
