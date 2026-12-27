"""NASA Technical Reports Server (NTRS) connector (1980-2026): aerospace, physics & space exploration reports."""

from __future__ import annotations

from typing import Iterator

from ..schema import ANCHOR_END, BASE_ERA_START, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient

NASA_NTRS_URL = "https://ntrs.nasa.gov/api/citations/search"


class NASANTRSConnector(BaseConnector):
    """Fetches public-domain NASA aerospace & scientific technical reports (1980-2026, zero-auth)."""

    name = "nasa_ntrs"
    domain = Domain.SCIENCE
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "nasa-ntrs-pub-date"
    throughput_tier = "api"
    native_precision = "day"
    description = "NASA Technical Reports Server aerospace & space science reports (1980-2026)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        with PoliteHTTPClient(min_interval_sec=0.3, timeout=25.0) as client:
            resp = client.get(
                NASA_NTRS_URL,
                params={
                    "published.gte": f"{year}-01-01",
                    "published.lte": f"{year}-12-31",
                    "page.size": min(limit * 3, 50),
                },
            )
            results = resp.json().get("results", [])
            for item in results:
                if yielded >= limit:
                    break
                cid = item.get("id")
                title = (item.get("title") or "").strip()
                abstract = (item.get("abstract") or "").strip()
                pubs = item.get("publications") or []
                pub_date = ""
                if pubs and isinstance(pubs, list):
                    pub_date = str(pubs[0].get("publicationDate") or "")
                if not pub_date:
                    pub_date = str(item.get("distributionDate") or f"{year}-06-15")
                if len(pub_date) < 4 or not pub_date[:4].isdigit() or int(pub_date[:4]) != year:
                    continue
                if not cid or not title or len(abstract) < 80:
                    continue

                subjects = ", ".join(item.get("subjectCategories") or [])
                text = f"{title}\nSubjects: {subjects}\n\n{abstract}" if subjects else f"{title}\n\n{abstract}"
                iso_ts = pub_date[:19] + "Z" if "T" in pub_date else f"{pub_date[:10]}T00:00:00Z"
                yield Document(
                    doc_id=f"nasa_ntrs:{cid}",
                    year=year,
                    timestamp=iso_ts,
                    source="nasa-ntrs",
                    domain=self.domain,
                    title=title,
                    text=text,
                    url=f"https://ntrs.nasa.gov/citations/{cid}",
                    causal_proof=f"nasa-ntrs:{cid}:{pub_date[:10]}",
                    token_count=estimate_tokens(text),
                    time_precision="day",
                )
                yielded += 1
