"""Crossref scholarly metadata & abstracts connector (1980-2026)."""

from __future__ import annotations

from typing import Iterator

from ..schema import ANCHOR_END, BASE_ERA_START, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient, html_to_text

CROSSREF_URL = "https://api.crossref.org/works"


class CrossrefConnector(BaseConnector):
    """Fetches cross-disciplinary scholarly abstracts across all publishers (1980-2026)."""

    name = "crossref"
    domain = Domain.SCIENCE
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "crossref-doi-pub-date"
    throughput_tier = "api"
    native_precision = "day"
    description = "Crossref global scholarly abstracts across engineering, econ, law & science (1980-2026)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        with PoliteHTTPClient(min_interval_sec=0.25) as client:
            resp = client.get(
                CROSSREF_URL,
                params={
                    "filter": f"from-pub-date:{year}-01-01,until-pub-date:{year}-12-31,has-abstract:true",
                    "rows": min(limit * 2, 50),
                    "select": "DOI,title,abstract,published,URL",
                },
            )
            items = resp.json().get("message", {}).get("items", [])
            for item in items:
                if yielded >= limit:
                    break
                doi = item.get("DOI") or ""
                titles = item.get("title") or []
                title = " ".join(str(titles[0]).split()) if titles else ""
                abstract = html_to_text(item.get("abstract") or "")
                pub_parts = (item.get("published") or {}).get("date-parts", [[None]])[0]
                if not pub_parts or pub_parts[0] != year:
                    continue
                if not doi or not title or len(abstract) < 80:
                    continue
                month = f"{pub_parts[1]:02d}" if len(pub_parts) > 1 and pub_parts[1] else "06"
                day = f"{pub_parts[2]:02d}" if len(pub_parts) > 2 and pub_parts[2] else "15"
                text = f"{title}\n\n{abstract}"
                yield Document(
                    doc_id=f"crossref:{doi}",
                    year=year,
                    timestamp=f"{year:04d}-{month}-{day}T00:00:00Z",
                    source="crossref",
                    domain=self.domain,
                    title=title,
                    text=text,
                    url=item.get("URL") or f"https://doi.org/{doi}",
                    causal_proof=f"crossref-doi:{doi}:{year}-{month}-{day}",
                    token_count=estimate_tokens(text),
                )
                yielded += 1
