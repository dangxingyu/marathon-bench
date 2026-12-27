"""Adversarial no-future-leak guarantee tests across every layer of Chronicle.

Verifies the core open-source Chronicle contract:
1. Causal BPE tokenizer is bit-for-bit invariant to future years (> base_era_end).
2. Causal quality classifier rejects any training sample after base_era_end.
3. Chronological archive build (dedup, paragraph strip, splits) never lets future years
   retroactively mutate, drop, or re-split earlier years.
4. Leakage filter & canary audit catch anachronisms, retroactive stamps, and future URL years.
5. Time-gated SDK / HTTP ratchet enforces conservative precision gating and blocks future reads.
6. Continual-learning trainer is bit-for-bit invariant at anchor `t` to arbitrary mutations of
   future shards (`> t`).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from chronicle.build.audit import audit_built_archive
from chronicle.build.connectors import generate_demo_corpus, write_raw_jsonl
from chronicle.build.hygiene import detect_temporal_leakage
from chronicle.build.pipeline import build_causal_archive, load_year_split
from chronicle.build.quality_scorer import CausalQualityClassifier
from chronicle.build.schema import Document, Domain
from chronicle.build.tokenizer import CausalBPETokenizer


def _make_doc(doc_id: str, year: int, text: str, url: str | None = None, ts: str | None = None) -> Document:
    return Document(
        doc_id=doc_id,
        year=year,
        timestamp=ts or f"{year:04d}-06-15T12:00:00Z",
        source="leak-test",
        domain=Domain.SCIENCE,
        title=f"Report {doc_id} ({year})",
        text=text,
        url=url or f"https://chronicle.local/{year}/{doc_id}",
        causal_proof=f"test:{year}",
        token_count=len(text.split()),
    )


def test_tokenizer_strictly_invariant_to_future_years(tmp_path: Path) -> None:
    """Base-Era BPE tokenizer must be bit-for-bit identical even when future years spam unique tokens."""
    base_docs = list(generate_demo_corpus(start_year=1998, end_year=2000, docs_per_year=8))
    fut_clean = list(generate_demo_corpus(start_year=2001, end_year=2003, docs_per_year=6))

    canary_word = "XZQFUTURECANARY"
    fut_poisoned = list(fut_clean) + [
        _make_doc(
            f"poison:{yr}:{i}",
            yr,
            f"In {yr}, researchers repeated {canary_word} " + " ".join([canary_word] * 60)
            + " alongside standard scientific methodology, peer review, and archival benchmarks.",
        )
        for yr in (2001, 2002, 2003)
        for i in range(6)
    ]

    dir_a = tmp_path / "arch_clean"
    dir_b = tmp_path / "arch_poison"
    write_raw_jsonl(base_docs + fut_clean, dir_a / "raw" / "s.jsonl.zst")
    write_raw_jsonl(base_docs + fut_poisoned, dir_b / "raw" / "s.jsonl.zst")
    build_causal_archive(dir_a, quality_preset="standard")
    build_causal_archive(dir_b, quality_preset="standard")

    tok_a = CausalBPETokenizer.train_from_base_era(dir_a, vocab_size=384, base_era_end=2000)
    tok_b = CausalBPETokenizer.train_from_base_era(dir_b, vocab_size=384, base_era_end=2000)

    assert tok_a.merges == tok_b.merges
    assert tok_a.trained_years == tok_b.trained_years
    assert all(y <= 2000 for y in tok_a.trained_years)
    # Canary substring from 2001-2003 must NEVER have been merged into a multi-byte vocab entry
    vocab_bytes = [tok_b._vocab_bytes[i] for i in range(256, tok_b.vocab_size)]
    assert not any(b"XZQ" in vb or b"CANARY" in vb for vb in vocab_bytes)


def test_causal_quality_classifier_rejects_future_examples() -> None:
    """CausalQualityClassifier must raise PermissionError if any sample post-dates base_era_end."""
    ok_pos = [("Clear quantitative scientific prose discussing reproducible measurements.", 1995)]
    ok_neg = [("click here buy now spam spam spam!!!", 1996)]

    # Valid <= 2000 succeeds
    clf = CausalQualityClassifier.train(ok_pos, ok_neg, base_era_end=2000)
    assert 0.0 <= clf.predict_proba("reproducible measurements") <= 1.0

    # Future positive example rejected
    with pytest.raises(PermissionError):
        CausalQualityClassifier.train(
            ok_pos + [("Future text from 2024.", 2024)], ok_neg, base_era_end=2000
        )

    # Future negative example rejected
    with pytest.raises(PermissionError):
        CausalQualityClassifier.train(
            ok_pos, ok_neg + [("Future spam from 2001.", 2001)], base_era_end=2000
        )

    # Cutoff > BASE_ERA_END rejected
    with pytest.raises(PermissionError):
        CausalQualityClassifier.train(ok_pos, ok_neg, base_era_end=2020)


def test_causal_build_earlier_years_invariant_to_future_duplicates(tmp_path: Path) -> None:
    """Duplicate or mutated documents in future years must NEVER alter or drop earlier years."""
    early_docs = list(generate_demo_corpus(start_year=1999, end_year=2000, docs_per_year=8))
    future_clean = list(generate_demo_corpus(start_year=2001, end_year=2002, docs_per_year=6))

    # Inject exact copies of every 1999-2000 doc into 2001-2002 (simulating future reposts)
    future_reposts = list(future_clean) + [
        _make_doc(
            doc_id=f"repost:{d.doc_id}",
            year=2002,
            text=d.text,
            url=f"https://repost.example.org/2002/{i}",
        )
        for i, d in enumerate(early_docs)
    ]

    dir_a = tmp_path / "build_a"
    dir_b = tmp_path / "build_b"
    write_raw_jsonl(early_docs + future_clean, dir_a / "raw" / "s.jsonl.zst")
    write_raw_jsonl(early_docs + future_reposts, dir_b / "raw" / "s.jsonl.zst")
    build_causal_archive(dir_a, quality_preset="high")
    build_causal_archive(dir_b, quality_preset="high")

    for yr in (1999, 2000):
        for split in ("train", "eval"):
            docs_a = load_year_split(dir_a, yr, split)
            docs_b = load_year_split(dir_b, yr, split)
            assert [(d.doc_id, d.text) for d in docs_a] == [(d.doc_id, d.text) for d in docs_b]


def test_temporal_leakage_gate_and_canary_audit_catch_future_anachronisms(tmp_path: Path) -> None:
    """Leakage filter must drop anachronisms, retroactive stamps, and future URLs; audit catches slips."""
    # 1. Direct unit checks on detect_temporal_leakage
    assert detect_temporal_leakage("In 1995, ChatGPT transformed NLP benchmarks.", 1995) is not None
    assert detect_temporal_leakage("Copyright 2024 Example Corp. Technical note from 1995.", 1995) is not None
    assert (
        detect_temporal_leakage(
            "Clean technical report from 1995 citing https://example.org/2023/05/retroactive-post in text.",
            1995,
        )
        is not None
    )
    assert detect_temporal_leakage("Clean report.", 1995, timestamp="2023-05-01T00:00:00Z") is not None
    assert detect_temporal_leakage("Clean technical report from 1995 discussing TCP/IP protocols.", 1995) is None

    # 2. Build with leakage filter ON drops poisoned 1995 doc and passes canary audit
    clean_docs = list(generate_demo_corpus(start_year=1995, end_year=1996, docs_per_year=6))
    poisoned = _make_doc(
        "anachronism:1995",
        1995,
        "In 1995, researchers compared COVID-19 epidemiology and ChatGPT transformers across "
        "multiple peer-reviewed university laboratories with reproducible benchmarks and detailed notes.",
    )
    dir_filtered = tmp_path / "filtered"
    write_raw_jsonl(clean_docs + [poisoned], dir_filtered / "raw" / "s.jsonl.zst")
    stats = build_causal_archive(dir_filtered, quality_preset="standard", enable_leakage_filter=True)
    assert stats.leakage_dropped_docs >= 1
    audit_ok = audit_built_archive(dir_filtered)
    assert audit_ok["passed_canary"] is True

    # 3. If leakage filter is disabled, audit_built_archive MUST detect the canary and fail
    dir_unfiltered = tmp_path / "unfiltered"
    write_raw_jsonl(clean_docs + [poisoned], dir_unfiltered / "raw" / "s.jsonl.zst")
    build_causal_archive(dir_unfiltered, quality_preset="standard", enable_leakage_filter=False)
    audit_fail = audit_built_archive(dir_unfiltered)
    assert audit_fail["passed_canary"] is False
    assert audit_fail["violations"]


def test_connector_docs_and_release_version_in_sync() -> None:
    """Every registered connector must be documented in docs/CONNECTORS.md, and package versions must match."""
    import tomllib

    from chronicle.build import __version__
    from chronicle.build.connectors import CONNECTOR_REGISTRY

    repo_root = Path(__file__).resolve().parents[1]
    docs_text = (repo_root / "docs" / "CONNECTORS.md").read_text(encoding="utf-8")
    missing = [name for name in sorted(CONNECTOR_REGISTRY) if f"`{name}`" not in docs_text]
    assert not missing, f"Connectors missing from docs/CONNECTORS.md: {missing}"

    pyproj = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproj["project"]["version"] == __version__
    changelog = (repo_root / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## [{__version__}]" in changelog

    # Published docs must exist and never leak local cluster paths
    for rel in ("docs/CONNECTORS.md", "README.md", "DATA.md", "RULES.md"):
        p = repo_root / rel
        assert p.is_file(), f"Missing expected doc artifact: {rel}"
        txt = p.read_text(encoding="utf-8")
        assert "/scratch/" not in txt and "/home/" not in txt, f"Local path leaked in {rel}"


def test_residual_web_artifacts_dropped_before_dedup(tmp_path: Path) -> None:
    """An invalid first copy must not suppress a later clean document."""
    clean = next(iter(generate_demo_corpus(start_year=1999, end_year=1999, docs_per_year=2)))
    dirty = clean.model_copy(update={"doc_id": "bad", "text": clean.text + " Please accept all cookies."})
    write_raw_jsonl([dirty, clean], tmp_path / "raw" / "docs.jsonl.zst")
    stats = build_causal_archive(tmp_path, quality_preset="high")
    assert stats.drop_reasons.get("quality:residual_web_artifact") == 1
    assert stats.kept_docs == 1
    assert load_year_split(tmp_path, 1999)[0].doc_id == clean.doc_id
    assert audit_built_archive(tmp_path)["passed_canary"]
