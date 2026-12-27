"""Comprehensive tests for Chronicle v0.2: connectors, hygiene, vectorized MinHash, sharding, exports & API."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from chronicle.build.audit import audit_built_archive
from chronicle.build.connectors import (
    CONNECTOR_REGISTRY,
    CheckpointStore,
    LocalBulkConnector,
    generate_demo_corpus,
    get_connector,
    html_to_text,
    write_raw_jsonl,
)
from chronicle.build.dedup import ParagraphBoilerplateStripper
from chronicle.build.export import BIN_MAGIC, export_binary_shards, export_hf_dataset_card, export_jsonl_zst
from chronicle.build.hygiene import (
    canonicalize_url,
    compute_compression_ratio,
    detect_language,
    detect_temporal_leakage,
    extract_clean_title,
    normalize_and_clean,
    score_and_check_quality,
)
from chronicle.build.pipeline import build_causal_archive, load_year_split
from chronicle.build.quality_scorer import CausalQualityClassifier, score_educational_quality
from chronicle.build.recipes import load_recipe
from chronicle.build.schema import Document, Domain, parse_token_budget


def test_causal_dedup_keeps_earliest_year(tmp_path: Path) -> None:
    """Identical text in 1995 and 2020 must keep 1995 and drop 2020, logging repost lag of 25 yrs."""
    dup_text = "TCP/IP specification RFC 791 defines the Internet Protocol for packet switched networks."
    docs = [
        Document(
            doc_id="later-2020",
            year=2020,
            timestamp="2020-05-01T00:00:00Z",
            source="web",
            domain=Domain.WEB,
            title="Reposted RFC",
            text=dup_text,
            causal_proof="cc-2020",
        ),
        Document(
            doc_id="earlier-1995",
            year=1995,
            timestamp="1995-03-01T00:00:00Z",
            source="rfc",
            domain=Domain.STANDARDS,
            title="Original RFC",
            text=dup_text,
            causal_proof="rfc-1995",
        ),
    ]
    write_raw_jsonl(docs, tmp_path / "raw" / "test.jsonl.zst", compress=True)
    stats = build_causal_archive(tmp_path)

    assert stats.kept_docs == 1
    assert stats.dedup_dropped_docs == 1
    assert stats.repost_lag_years.get(25) == 1
    assert 1995 in stats.per_year
    assert 2020 not in stats.per_year

    docs_1995 = load_year_split(tmp_path, 1995, "train") + load_year_split(tmp_path, 1995, "eval")
    assert len(docs_1995) == 1
    assert docs_1995[0].doc_id == "earlier-1995"


def test_connector_registry_coverage_and_budget_presets(tmp_path: Path) -> None:
    """Verify 64 connectors cover every decade 1980-2026 with >=18 real sources per year."""
    assert len(CONNECTOR_REGISTRY) >= 64
    for y in (1980, 1985, 1991, 1996, 2001, 2008, 2015, 2020, 2026):
        supporting = [
            name for name, cls in CONNECTOR_REGISTRY.items()
            if name not in ("demo", "local_bulk") and cls().supports_year(y)
        ]
        assert len(supporting) >= 18, f"Expected >=18 real connectors for {y}, got {len(supporting)}: {supporting}"

    assert parse_token_budget("10b") == 10_000_000_000
    assert parse_token_budget("50b") == 50_000_000_000
    assert parse_token_budget("250m") == 250_000_000

    cleaned = html_to_text("<html><head><style>x</style><script>bad()</script></head><body><nav>menu</nav><article><h1>Title</h1><p>Body &amp; 1999</p><table><tr><td>ColA</td><td>ColB</td></tr></table></article></body></html>")
    assert "bad" not in cleaned and "menu" not in cleaned
    assert "Title" in cleaned and "Body & 1999" in cleaned
    assert "ColA ColB" in cleaned

    ckpt = CheckpointStore(tmp_path / "ckpt.json")
    ckpt.mark_done("rfc", 1983, 5, tokens=1200)
    assert CheckpointStore(tmp_path / "ckpt.json").is_done("rfc", 1983)
    assert get_connector("hf_fineweb_edu").throughput_tier == "bulk"
    assert get_connector("gh_archive").throughput_tier == "bulk"
    assert get_connector("alfred_macro").start_year == 1980


def test_hygiene_pii_leakage_and_vectorized_minhash(tmp_path: Path) -> None:
    """Verify PII redaction, temporal leakage checks, valid forecast preservation & vectorized MinHash LSH."""
    assert detect_temporal_leakage("In 1995, economists forecast global energy demand by 2025 to double.", 1995) is None
    assert detect_temporal_leakage("Early essay. Copyright 2024 Example Corp.", 1998) is not None
    assert detect_temporal_leakage("Analysis of COVID-19 supply chains in global trade.", 2005) is not None
    assert detect_temporal_leakage("Clean text", 1995, timestamp="2020-01-01T00:00:00Z") is not None

    redacted = normalize_and_clean("Contact alice@example.com or 415-555-0199 SSN 123-45-6789.", redact_pii=True)
    assert "[EMAIL]" in redacted and "[PHONE]" in redacted and "[SSN]" in redacted
    assert "alice@example.com" not in redacted

    base_article = (
        "The Internet Engineering Task Force published core routing specifications for autonomous systems "
        "using Border Gateway Protocol to exchange reachability information across backbone networks "
        "and maintain loop-free packet forwarding tables worldwide."
    )
    docs = [
        Document(
            doc_id="orig-1998",
            year=1998,
            timestamp="1998-04-10T00:00:00Z",
            source="rfc",
            domain=Domain.STANDARDS,
            title="BGP Routing",
            text=base_article,
            causal_proof="rfc-1998",
        ),
        Document(
            doc_id="repost-2020",
            year=2020,
            timestamp="2020-07-01T00:00:00Z",
            source="commoncrawl",
            domain=Domain.WEB,
            title="Mirror of BGP Routing",
            text="Archived mirror: " + base_article,
            causal_proof="cc-2020",
        ),
        Document(
            doc_id="leaky-1999",
            year=1999,
            timestamp="1999-09-01T00:00:00Z",
            source="wayback",
            domain=Domain.WEB,
            title="Leaky Page",
            text="Some 1999 article about dial-up modems and web browsers. Updated: 2024.",
            causal_proof="wb-1999",
        ),
    ]
    write_raw_jsonl(docs, tmp_path / "raw" / "year=1998" / "a.jsonl.zst")
    write_raw_jsonl([docs[1]], tmp_path / "raw" / "year=2020" / "b.jsonl.zst")
    write_raw_jsonl([docs[2]], tmp_path / "raw" / "year=1999" / "c.jsonl.zst")

    stats = build_causal_archive(tmp_path, max_docs_per_shard=1)
    assert stats.kept_docs == 1
    assert stats.leakage_dropped_docs == 1
    assert stats.near_dedup_dropped_docs == 1
    assert stats.repost_lag_years.get(22) == 1


def test_exporters_recipes_and_local_bulk(tmp_path: Path) -> None:
    """Verify binary .bin shards, JSONL.zst export, HF dataset card, YAML recipes, and LocalBulkConnector."""
    write_raw_jsonl(generate_demo_corpus(start_year=1999, end_year=2001, docs_per_year=6), tmp_path / "raw" / "s.jsonl.zst")
    build_causal_archive(tmp_path, max_docs_per_shard=3)

    # Multi-part parquet sharding worked
    shards_2000 = list((tmp_path / "shards" / "year=2000").glob("train-*.parquet"))
    assert len(shards_2000) >= 2

    # Binary shard export
    bin_res = export_binary_shards(tmp_path, tmp_path / "exp_bin", tokenizer="byte")
    assert bin_res["files"] >= 6 and bin_res["tokens"] > 0
    raw_hdr = (tmp_path / "exp_bin" / "year=2000" / "train.bin").read_bytes()[:20]
    magic, ver, tok_count, vocab = struct.unpack("<4sIQI", raw_hdr)
    assert magic == BIN_MAGIC and ver == 1 and tok_count > 0 and vocab == 257

    # JSONL.zst export + LocalBulkConnector round-trip
    j_res = export_jsonl_zst(tmp_path, tmp_path / "exp_jsonl")
    assert j_res["docs"] == 18
    bulk = LocalBulkConnector(input_path=tmp_path / "exp_jsonl", date_col="timestamp", source_name="roundtrip")
    rt_docs = list(bulk.fetch_year(2000, limit=10))
    assert len(rt_docs) == 6

    # HF Dataset Card
    card = export_hf_dataset_card(tmp_path)
    assert card.exists() and "Chronicle Archive" in card.read_text(encoding="utf-8")

    # Built-in YAML recipes validate cleanly
    repo_root = Path(__file__).resolve().parents[1]
    for name in ("speedrun_10b.yaml", "scale_50b.yaml", "quick_real_sample.yaml"):
        rec = load_recipe(repo_root / "recipes" / name)
        assert len(rec.sources) >= 10


def test_data_quality_v2_ocr_lang_url_para_and_two_phase_dedup(tmp_path: Path) -> None:
    """Verify v2 FineWeb/Dolma/Gopher data hygiene, OCR repair, language ID, URL/para dedup & two-phase commit."""
    # 1. Retroactive date-span, numeric date & future-year embedded URL leakage detection
    assert detect_temporal_leakage("Classic essay. © 1995-2024 Example Press.", 1998) is not None
    assert detect_temporal_leakage("Memo on networks. Updated 03/15/2024.", 1999) is not None
    assert detect_temporal_leakage("See https://news.example.com/2024/05/story for details.", 1998) is not None
    # Legitimate 1995 forecast must pass
    assert detect_temporal_leakage("Economists projected in 1995 that by 2025 clean energy output would triple.", 1995) is None
    # Pre-2004 college "facebook" directory must NOT trigger social network anachronism
    assert detect_temporal_leakage("The 1996 freshman facebook directory listed dormitory phone numbers.", 1996) is None

    # 2. OCR repair: ligatures, line-break de-hyphenation, invisible chars, paragraph preservation
    ocr_raw = "Distributed comput-\ning achieves high efﬁciency\u00ad across nodes.\n\nSecond paragraph with ﬂow control."
    ocr_clean = normalize_and_clean(ocr_raw)
    assert "computing" in ocr_clean and "efficiency" in ocr_clean and "flow control" in ocr_clean
    assert "\u00ad" not in ocr_clean and "\n\n" in ocr_clean

    # 3. Canonical URL normalization (Wayback prefix + www + utm params)
    u1 = canonicalize_url("https://web.archive.org/web/20200101120000id_/http://www.Example.COM/news/article/?utm_source=x&id=7#top")
    u2 = canonicalize_url("https://example.com/news/article?id=7")
    assert u1 == u2 == "example.com/news/article?id=7"

    # 4. Zero-dependency language ID
    en_lang, _ = detect_language("The Internet protocol defines packet forwarding across autonomous networks for reliable routing.")
    fr_lang, _ = detect_language("Le protocole réseau permet de transmettre des paquets dans les systèmes distribués avec une grande fiabilité.")
    assert en_lang == "en"
    assert fr_lang == "fr"

    # 5. Dolma-style recurring paragraph boilerplate stripper
    stripper = ParagraphBoilerplateStripper(min_para_chars=40, max_occurrences=2)
    boiler = "Subscribe to our weekly newsletter for breaking technology coverage delivered directly to your inbox every Monday morning."
    for i in range(2):
        stripper.commit(f"Unique story number {i} about microprocessors and memory hierarchies.\n\n{boiler}")
    cleaned_3rd = stripper.clean_paragraphs(f"Third unique story about fiber optic submarine cables.\n\n{boiler}")
    assert "fiber optic" in cleaned_3rd and "Subscribe to our weekly newsletter" not in cleaned_3rd
    assert stripper.stripped_paragraphs == 1

    # 6. End-to-end pipeline: require_english drops French, Gopher 5-gram drops spam, URL dedup catches mirror
    spam_text = " ".join(["buy cheap widgets online today fast shipping"] * 25) + "."
    good_en = (
        "In 1995 the research laboratory deployed a new packet switching router architecture "
        "capable of handling gigabit optical links across academic campuses with low latency. "
        "Detailed measurements confirmed stable queue lengths under bursty traffic patterns."
    )
    french_doc = (
        "En 1995, le laboratoire de recherche a déployé une nouvelle architecture de routage "
        "pour les réseaux optiques dans les universités européennes avec une faible latence "
        "et des performances très stables pour tous les utilisateurs."
    )
    docs_quality = [
        Document(
            doc_id="en-orig",
            year=1995,
            timestamp="1995-05-01T00:00:00Z",
            source="wayback",
            domain=Domain.WEB,
            title="Optical Router 1995",
            text=good_en,
            url="https://web.archive.org/web/19950501id_/http://www.lab.edu/router.html?utm_source=feed",
            causal_proof="wb-1995",
        ),
        Document(
            doc_id="en-url-dup",
            year=1996,
            timestamp="1996-01-10T00:00:00Z",
            source="commoncrawl",
            domain=Domain.WEB,
            title="Mirror Optical Router",
            text=(
                "An independently rewritten historical summary of the same canonical page in the archive "
                "so that only canonical URL deduplication catches the cross-source mirror cleanly."
            ),
            url="https://lab.edu/router.html",
            causal_proof="cc-1996",
        ),
        Document(
            doc_id="fr-1995",
            year=1995,
            timestamp="1995-06-01T00:00:00Z",
            source="web",
            domain=Domain.WEB,
            title="Routage Optique",
            text=french_doc,
            causal_proof="web-fr",
        ),
        Document(
            doc_id="spam-1995",
            year=1995,
            timestamp="1995-07-01T00:00:00Z",
            source="web",
            domain=Domain.WEB,
            title="Spam",
            text=spam_text,
            causal_proof="web-spam",
        ),
    ]
    d1 = tmp_path / "q_test"
    write_raw_jsonl(docs_quality, d1 / "raw" / "mix.jsonl.zst")
    st1 = build_causal_archive(d1, require_english=True)
    assert st1.kept_docs == 1
    assert st1.url_dedup_dropped_docs == 1
    assert st1.quality_dropped_docs == 2  # French doc + repetitive 5-gram spam

    # 7. Two-phase dedup commit: budget-dropped doc in 1995 MUST NOT suppress its 1996 copy!
    high_q_1995 = (
        "High quality foundational paper on distributed consensus protocols in asynchronous networks. "
        "It establishes rigorous fault tolerance bounds for state machine replication across clusters. "
        "Formal proofs demonstrate safety guarantees under partial synchrony and bounded message delays."
    )
    shared_text = (
        "Secondary technical note describing compiler register allocation heuristics for RISC pipelines. "
        "Graph coloring techniques reduce memory spills during inner loop execution on workstations."
    )
    d2 = tmp_path / "two_phase"
    write_raw_jsonl(
        [
            Document(
                doc_id="hq-1995",
                year=1995,
                timestamp="1995-02-01T00:00:00Z",
                source="rfc",
                domain=Domain.STANDARDS,
                title="Consensus Paper",
                text=high_q_1995,
                causal_proof="rfc-95",
            ),
            Document(
                doc_id="dropped-1995",
                year=1995,
                timestamp="1995-03-01T00:00:00Z",
                source="web",
                domain=Domain.WEB,
                title="Compiler Note 1995",
                text=shared_text,
                causal_proof="web-95",
            ),
            Document(
                doc_id="kept-1996",
                year=1996,
                timestamp="1996-03-01T00:00:00Z",
                source="web",
                domain=Domain.WEB,
                title="Compiler Note 1996",
                text=shared_text,
                causal_proof="web-96",
            ),
        ],
        d2 / "raw" / "tp.jsonl.zst",
    )
    # Tiny total budget so 1995 keeps only 1 doc (hq-1995) and drops dropped-1995 by budget;
    # 1996 must then STILL keep kept-1996 (not falsely deduped against the dropped 1995 doc!).
    st2 = build_causal_archive(d2, max_tokens=2000, enable_domain_balance=False)
    assert st2.budget_dropped_docs == 1
    assert st2.exact_dedup_dropped_docs == 0
    assert st2.kept_docs == 2
    assert 1995 in st2.per_year and 1996 in st2.per_year


def test_high_quality_clean_v3_scrubber_presets_causal_scorer_and_audit(tmp_path: Path) -> None:
    """Verify v3 deep CSS/nav/email scrubbing, zlib entropy, Gopher gates, high preset, CausalQualityClassifier & audit."""
    # 1. Deep scrubber cleans CSS blocks, nav bars, breadcrumbs, wiki brackets & email signatures
    dirty_web = (
        "#jsDisabledContent { display:none; }\n"
        "My Account | Sign In | Register | Cart\n"
        "Home > Science > Physics\n"
        "Quantum Electrodynamics Explained[1][citation needed]\n\n"
        "Therefore, quantum electrodynamics demonstrates how charged particles interact through photons.\n"
        "Experimental measurements confirm theoretical predictions to extraordinary precision across energy scales.\n"
        "-- \nSent from my iPhone\n"
    )
    cleaned = normalize_and_clean(dirty_web)
    assert "#jsDisabledContent" not in cleaned
    assert "My Account | Sign In" not in cleaned
    assert "Home > Science > Physics" not in cleaned
    assert "[1]" not in cleaned and "[citation needed]" not in cleaned
    assert "Sent from my iPhone" not in cleaned
    assert "Quantum Electrodynamics Explained" in cleaned
    assert extract_clean_title(dirty_web) == "Quantum Electrodynamics Explained"

    # 2. Zlib entropy & Gopher bullet/ellipsis/stopword filters
    low_entropy = ("alpha beta gamma delta epsilon zeta eta theta " * 40).strip() + "."
    assert compute_compression_ratio(low_entropy) < 0.16
    _, _, _, _, reason_ent = score_and_check_quality(low_entropy)
    assert reason_ent == "quality:low_entropy_repetitive"

    topics = [
        "Distributed networking protocols and packet switching hardware",
        "Monetary policy adjustments across European central banks",
        "Molecular biology sequencing methods in modern laboratories",
        "Operating system kernel scheduling for multiprocessor servers",
        "Semiconductor lithography advances and silicon wafer yields",
        "Constitutional law precedents regarding interstate commerce",
        "Atmospheric climate modeling using coupled ocean simulations",
        "Cryptographic public key exchange over untrusted channels",
        "Compiler optimization passes for superscalar architectures",
        "Aerospace propulsion testing for orbital launch vehicles",
    ]
    bullet_farm = "\n".join(f"- {t}" for t in topics)
    _, _, _, _, reason_bul = score_and_check_quality(bullet_farm)
    assert reason_bul == "quality:gopher_bullet_list"

    truncated_rss = "\n".join(f"{t}..." for t in topics)
    _, _, _, _, reason_ell = score_and_check_quality(truncated_rss)
    assert reason_ell == "quality:gopher_truncated_ellipsis"

    # 3. Educational scorer & `high` quality preset cleanly separate gold knowledge from SEO/clickbait
    gold_prose = (
        "In 1992, central banks analyzed how inflation targeting frameworks stabilize long-term expectations.\n\n"
        "Specifically, empirical evidence from several economies demonstrates that transparent monetary policy rules "
        "reduce interest rate volatility. However, fiscal discipline remains necessary because persistent deficits "
        "can undermine credibility. Consequently, economists developed theoretical models comparing discretionary "
        "intervention against rule-based Taylor policies across business cycles.\n\n"
        "Furthermore, historical measurements of output gaps and consumer price indices indicate that clear "
        "communication improves market coordination and lowers the cost of disinflation."
    )
    seo_junk = (
        "Buy now! Discount code available today! Click here for free shipping and limited time offer on gadgets. "
        "Add to cart and checkout now! Don't miss out on this sponsored content and affiliate link deal. "
        "Subscribe today, follow us on social media, like and subscribe, and leave a reply below!"
    )
    assert score_educational_quality(gold_prose, Domain.FINANCE) > 0.65
    assert score_educational_quality(seo_junk, Domain.WEB) < 0.25

    _, _, _, _, r_gold = score_and_check_quality(gold_prose, domain=Domain.FINANCE, preset="high")
    _, _, _, _, r_seo = score_and_check_quality(seo_junk, domain=Domain.WEB, preset="high")
    assert r_gold is None
    assert r_seo is not None

    # 4. Strictly Causal Base-Era-Only DCLM Quality Classifier (hard rejection of >2000 data!)
    with pytest.raises(PermissionError):
        CausalQualityClassifier.train(positives=[(gold_prose, 2005)], negatives=[(seo_junk, 1995)])

    clf = CausalQualityClassifier.train(
        positives=[(gold_prose, 1992), (cleaned, 1995)],
        negatives=[(seo_junk, 1995), ("Click here buy now promo code free shipping discount offer.", 1998)],
    )
    clf_path = clf.save(tmp_path / "causal_scorer.json")
    loaded_clf = CausalQualityClassifier.load(clf_path)
    assert loaded_clf.predict_proba(gold_prose) > loaded_clf.predict_proba(seo_junk)

    # 5. End-to-end `high` preset build + causal scorer + `audit_built_archive` canary verification
    d3 = tmp_path / "clean_build"
    write_raw_jsonl(
        [
            Document(
                doc_id="gold-1992",
                year=1992,
                timestamp="1992-06-15T12:00:00Z",
                source="fomc",
                domain=Domain.FINANCE,
                title="#jsDisabledContent { display:none; }\nMonetary Policy & Inflation Targeting",
                text="#jsDisabledContent { display:none; }\nHome | About | Contact\n\n" + gold_prose,
                url="https://fed.example.org/1992/inflation",
                causal_proof="fomc-1992",
            ),
            Document(
                doc_id="seo-1992",
                year=1992,
                timestamp="1992-07-01T12:00:00Z",
                source="web",
                domain=Domain.WEB,
                title="Buy Cheap Deals Now",
                text=seo_junk,
                url="https://spam.example.org/deals",
                causal_proof="web-1992",
            ),
        ],
        d3 / "raw" / "mix.jsonl.zst",
    )
    st3 = build_causal_archive(d3, quality_preset="high", causal_scorer_path=clf_path)
    assert st3.kept_docs == 1
    assert st3.quality_dropped_docs == 1

    # Audit must pass 100% of zero-contamination canaries & verify CSS was stripped from both title and text
    rep = audit_built_archive(d3)
    assert rep["passed_canary"] is True
    assert rep["violations"] == {}
    assert rep["total_docs"] == 1
    assert rep["quality_quantiles"]["mean"] >= 0.60
    assert "#jsDisabledContent" not in rep["lowest_kept_samples"][0]["title"]
