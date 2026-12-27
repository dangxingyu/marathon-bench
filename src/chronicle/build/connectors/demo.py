"""Deterministic offline demo corpus connector (1980-2026) for instant local testing & CI."""

from __future__ import annotations

import hashlib
from typing import Iterator

from ..schema import ANCHOR_END, BASE_ERA_START, Document, Domain, estimate_tokens
from .base import BaseConnector

HISTORICAL_EVENTS_BY_YEAR: dict[int, list[tuple[Domain, str, str]]] = {
    1980: [
        (Domain.STANDARDS, "Usenet and Early ARPANET Protocols", "In 1980, Usenet connected Duke University and UNC over dial-up UUCP links while TCP/IP specifications matured."),
        (Domain.NEWS, "Smalltalk-80 and Personal Computing", "Xerox PARC released Smalltalk-80, popularizing object-oriented programming and graphical windows."),
    ],
    1983: [
        (Domain.STANDARDS, "ARPANET Flag Day TCP/IP Transition", "On January 1, 1983, ARPANET switched from NCP to TCP/IP, establishing the foundation of the modern Internet."),
    ],
    1989: [
        (Domain.SCIENCE, "Information Management: A Proposal", "Tim Berners-Lee at CERN proposed a distributed hypertext system that would become the World Wide Web."),
    ],
    1991: [
        (Domain.CODE, "Linux 0.01 Kernel Announcement", "Linus Torvalds posted to comp.os.minix announcing a free hobby operating system kernel for 386 AT clones."),
        (Domain.SCIENCE, "Los Alamos Physics Preprint Archive (arXiv)", "Paul Ginsparg launched xxx.lanl.gov to distribute high-energy physics preprints electronically."),
    ],
    1995: [
        (Domain.WEB, "Commercial Web Browsers and Java", "Netscape Navigator and Java 1.0 accelerated interactive web adoption across consumer households."),
    ],
    1998: [
        (Domain.SCIENCE, "The Anatomy of a Large-Scale Hypertextual Web Search Engine", "Sergey Brin and Lawrence Page published the PageRank paper describing the Google prototype."),
    ],
    2000: [
        (Domain.NEWS, "Y2K Transition and Dot-Com Peak", "Global systems passed the Year 2000 rollover cleanly while internet valuations peaked in March 2000."),
    ],
    2001: [
        (Domain.WIKI, "Wikipedia Launch", "Wikipedia launched in January 2001 as an open collaboratively edited online encyclopedia."),
    ],
    2004: [
        (Domain.SCIENCE, "MapReduce: Simplified Data Processing on Large Clusters", "Jeffrey Dean and Sanjay Ghemawat introduced MapReduce for distributed fault-tolerant batch computation."),
    ],
    2007: [
        (Domain.NEWS, "Capacitive Touchscreen Smartphones", "Apple introduced the first iPhone in 2007, shifting consumer computing toward mobile web and apps."),
    ],
    2012: [
        (Domain.SCIENCE, "AlexNet ImageNet Classification", "Krizhevsky, Sutskever, and Hinton trained a deep convolutional neural network on GPUs, winning ImageNet 2012."),
    ],
    2017: [
        (Domain.SCIENCE, "Attention Is All You Need", "Vaswani et al. introduced the Transformer architecture relying entirely on self-attention mechanisms."),
    ],
    2020: [
        (Domain.SCIENCE, "Scaling Laws and GPT-3", "Language models demonstrated predictable power-law scaling and emergent few-shot in-context learning."),
    ],
    2023: [
        (Domain.CODE, "Open-Weight Foundation Models", "Compact open-weight Transformer models and efficient fine-tuning made local LLM research widely accessible."),
    ],
    2026: [
        (Domain.SCIENCE, "Time-Gated Continual Learning Benchmarks", "Temporal sandboxes and chronological internet archives emerged to evaluate continual learning without hindsight bias."),
    ],
}


class DemoConnector(BaseConnector):
    name = "demo"
    domain = Domain.WEB
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "demo-deterministic"
    description = "Offline deterministic historical + synthetic corpus (1980-2026) for testing"

    def fetch_year(self, year: int, limit: int = 12) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        domains = [Domain.SCIENCE, Domain.WEB, Domain.NEWS, Domain.STANDARDS, Domain.CODE, Domain.WIKI]
        idx = 0
        domain_notes = {
            Domain.SCIENCE: (
                "Experimental methodology, statistical validation, peer review, and reproducible "
                "laboratory measurements established a quantitative baseline for subsequent studies."
            ),
            Domain.WEB: (
                "Distributed hypertext publishing, open protocol interoperability, and archival "
                "indexing shaped how technical documentation and public reports were circulated."
            ),
            Domain.NEWS: (
                "Contemporary briefings summarized macroeconomic indicators, regulatory hearings, "
                "infrastructure deployments, and industrial supply developments reported during the period."
            ),
            Domain.STANDARDS: (
                "Working groups specified wire formats, packet headers, reference implementations, "
                "and conformance test suites to guarantee interoperable network behavior."
            ),
            Domain.CODE: (
                "Systems programmers documented compiler optimizations, memory management routines, "
                "kernel interfaces, and open-source maintenance practices across production releases."
            ),
            Domain.WIKI: (
                "Encyclopedic reference entries synthesized historical definitions, biographical "
                "context, and technical summaries verified strictly from contemporary citations."
            ),
        }
        for domain, title, body in HISTORICAL_EVENTS_BY_YEAR.get(year, []):
            if idx >= limit:
                return
            doc_id = f"demo:{year}:milestone:{idx}"
            note = domain_notes.get(domain, domain_notes[Domain.SCIENCE])
            full_text = (
                f"[{year}] {title}. {body} "
                f"Contemporaneous technical analysis in {year} emphasized verifiable primary records, "
                f"transparent empirical benchmarks, and strictly chronological provenance. {note}"
            )
            yield Document(
                doc_id=doc_id,
                year=year,
                timestamp=f"{year:04d}-06-15T12:00:00Z",
                source="demo-curated",
                domain=domain,
                title=title,
                text=full_text,
                url=f"https://chronicle.local/{year}/{doc_id}",
                causal_proof=f"demo-curated:{year}",
                token_count=estimate_tokens(full_text),
            )
            idx += 1

        while idx < limit:
            domain = domains[idx % len(domains)]
            month = (idx % 12) + 1
            day = min(28, (idx * 2) + 1)
            digest = hashlib.md5(f"{year}-{idx}-{domain.value}".encode()).hexdigest()[:8]
            title = f"Chronicle {year} #{idx} ({domain.value})"
            note = domain_notes[domain]
            text = (
                f"In {year}, researchers and engineers in the {domain.value} domain documented "
                f"developments specific to epoch_{year} (record {digest}, entry {idx} of {month:02d}/{day:02d}). "
                f"Key marker token: era_{year}_{domain.value}_{idx}. "
                f"{note} "
                f"Empirical evaluations published in {year} compared throughput, error rates, "
                f"and archival integrity across independent institutions without relying on later revisions. "
                f"No events after {year} are referenced in this snapshot."
            )
            yield Document(
                doc_id=f"demo:{year}:{idx:04d}",
                year=year,
                timestamp=f"{year:04d}-{month:02d}-{day:02d}T00:00:00Z",
                source="demo-synthetic",
                domain=domain,
                title=title,
                text=text,
                url=f"https://chronicle.local/{year}/{idx}",
                causal_proof=f"demo-archive:{year}-{month:02d}-{day:02d}",
                token_count=estimate_tokens(text),
            )
            idx += 1


def generate_demo_corpus(
    start_year: int = BASE_ERA_START,
    end_year: int = ANCHOR_END,
    docs_per_year: int = 12,
) -> Iterator[Document]:
    conn = DemoConnector()
    for year in range(start_year, end_year + 1):
        yield from conn.fetch_year(year, limit=docs_per_year)
