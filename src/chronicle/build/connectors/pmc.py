"""PubMed Central (PMC) Open Access FULL-TEXT scientific articles connector (1980-2026)."""

from __future__ import annotations

from typing import Iterator

from ..schema import ANCHOR_END, BASE_ERA_START, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
BIOC_JSON_URL = "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/PMC{pmcid}/unicode"


class PMCFullTextConnector(BaseConnector):
    """Fetches complete open-access scientific paper bodies (not just abstracts) via NCBI BioC API."""

    name = "pmc_fulltext"
    domain = Domain.SCIENCE
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "pmc-open-access-pub-year"
    throughput_tier = "stream"
    native_precision = "year"
    description = "PubMed Central Open Access full-text scientific papers (1980-2026) via BioC JSON"

    def __init__(self, max_chars: int = 40_000) -> None:
        self.max_chars = max_chars

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        with PoliteHTTPClient(min_interval_sec=0.4) as client:
            resp = client.get(
                ESEARCH_URL,
                params={
                    "db": "pmc",
                    "term": f"{year}[dp] AND open access[filter]",
                    "retmax": max(limit * 3, 15),
                    "sort": "relevance",
                    "retmode": "json",
                },
            )
            pmcids = resp.json().get("esearchresult", {}).get("idlist", [])
            for pmcid in pmcids:
                if yielded >= limit:
                    break
                try:
                    bioc = client.get(BIOC_JSON_URL.format(pmcid=pmcid)).json()
                except Exception:
                    continue
                if not isinstance(bioc, list) or not bioc:
                    continue
                docs = bioc[0].get("documents", [])
                if not docs:
                    continue
                passages = docs[0].get("passages", [])
                title = ""
                chunks: list[str] = []
                pub_year_found: int | None = None

                for p in passages:
                    infons = p.get("infons", {})
                    if pub_year_found is None and infons.get("year"):
                        try:
                            pub_year_found = int(str(infons["year"])[:4])
                        except ValueError:
                            pass
                    sec_type = (infons.get("section_type") or infons.get("type") or "").lower()
                    if sec_type in ("ref", "references", "footnote", "comp_int"):
                        continue
                    txt = (p.get("text") or "").strip()
                    if not txt:
                        continue
                    if not title and sec_type == "title":
                        title = txt
                    chunks.append(txt)

                if pub_year_found is not None and pub_year_found != year:
                    continue
                full_text = "\n\n".join(chunks)[: self.max_chars].strip()
                if len(full_text) < 300:
                    continue
                yield Document(
                    doc_id=f"pmc:PMC{pmcid}",
                    year=year,
                    timestamp=f"{year:04d}-06-15T00:00:00Z",
                    source="pmc-open-access",
                    domain=self.domain,
                    title=title or f"PMC{pmcid}",
                    text=full_text,
                    url=f"https://pmc.ncbi.nlm.nih.gov/articles/PMC{pmcid}/",
                    causal_proof=f"pmc-bioc:PMC{pmcid}:{year}",
                    token_count=estimate_tokens(full_text),
                )
                yielded += 1
