"""PubMed / NCBI E-utilities connector (1980-2026): biomedical & scientific abstracts."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Iterator

from ..schema import ANCHOR_END, BASE_ERA_START, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


class PubMedConnector(BaseConnector):
    name = "pubmed"
    domain = Domain.SCIENCE
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "pubmed-publication-year"
    native_precision = "year"
    description = "NCBI PubMed scientific abstracts spanning the entire 1980-2026 range"

    def __init__(self, topic_filter: str = "hasabstract[text] AND English[la]") -> None:
        self.topic_filter = topic_filter

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        # NCBI allows up to 3 req/sec without API key
        with PoliteHTTPClient(min_interval_sec=0.4) as client:
            term = f"{year}[dp] AND {self.topic_filter}"
            search_resp = client.get(
                ESEARCH_URL,
                params={
                    "db": "pubmed",
                    "term": term,
                    "retmax": max(limit * 2, 10),
                    "sort": "relevance",
                    "retmode": "json",
                },
            )
            pmids = search_resp.json().get("esearchresult", {}).get("idlist", [])
            if not pmids:
                return

            fetch_resp = client.get(
                EFETCH_URL,
                params={"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"},
            )
            root = ET.fromstring(fetch_resp.content)

            yielded = 0
            for article in root.findall(".//PubmedArticle"):
                if yielded >= limit:
                    break
                pmid_el = article.find(".//MedlineCitation/PMID")
                title_el = article.find(".//ArticleTitle")
                abstract_els = article.findall(".//Abstract/AbstractText")
                pub_year_el = article.find(".//JournalIssue/PubDate/Year")
                if pmid_el is None or not pmid_el.text:
                    continue
                pmid = pmid_el.text.strip()
                pub_year = int(pub_year_el.text.strip()) if (pub_year_el is not None and pub_year_el.text and pub_year_el.text.strip().isdigit()) else year
                if pub_year != year:
                    continue

                title = "".join(title_el.itertext()).strip() if title_el is not None else f"PMID {pmid}"
                abstract_parts = ["".join(el.itertext()).strip() for el in abstract_els if "".join(el.itertext()).strip()]
                if not abstract_parts:
                    continue
                text = f"{title}\n\n" + "\n".join(abstract_parts)

                yield Document(
                    doc_id=f"pubmed:{pmid}",
                    year=pub_year,
                    timestamp=f"{pub_year:04d}-06-15T00:00:00Z",
                    source="pubmed",
                    domain=self.domain,
                    title=title,
                    text=text,
                    url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    causal_proof=f"pubmed-dp:{pmid}:{pub_year}",
                    token_count=estimate_tokens(text),
                )
                yielded += 1
