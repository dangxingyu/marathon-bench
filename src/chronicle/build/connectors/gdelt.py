"""GDELT DOC 2.0 News connector (2017-2026): global news coverage gated strictly by seendate."""

from __future__ import annotations

from typing import Iterator

from ..schema import ANCHOR_END, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient, html_to_text

GDELT_DOC_API = "https://api.gdeltproject.org/api/v2/doc/doc"


class GDELTNewsConnector(BaseConnector):
    name = "gdelt"
    domain = Domain.NEWS
    start_year = 2017
    end_year = ANCHOR_END
    causal_proof_kind = "gdelt-seendate"
    description = "GDELT global news articles (2017-2026) gated by exact crawl seendate"

    def __init__(self, query: str = "sourcelang:eng (economy OR technology OR science OR election)", fetch_body: bool = False) -> None:
        self.query = query
        self.fetch_body = fetch_body

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        with PoliteHTTPClient(min_interval_sec=0.5, timeout=25.0) as client:
            resp = client.get(
                GDELT_DOC_API,
                params={
                    "query": self.query,
                    "mode": "ArtList",
                    "maxrecords": min(limit * 2, 75),
                    "startdatetime": f"{year}0101000000",
                    "enddatetime": f"{year}1231235959",
                    "format": "json",
                },
            )
            articles = resp.json().get("articles", [])
            for idx, art in enumerate(articles):
                if yielded >= limit:
                    break
                seendate = art.get("seendate", "")  # format: YYYYMMDDTHHMMSSZ
                if len(seendate) < 8 or int(seendate[:4]) != year:
                    continue
                title = (art.get("title") or "").strip()
                url = art.get("url") or ""
                domain_name = art.get("domain") or ""
                if not title or not url:
                    continue
                iso_ts = (
                    f"{seendate[0:4]}-{seendate[4:6]}-{seendate[6:8]}"
                    f"T{seendate[9:11]}:{seendate[11:13]}:{seendate[13:15]}Z"
                    if len(seendate) >= 15
                    else f"{year:04d}-06-15T00:00:00Z"
                )
                text = f"{title}\nSource: {domain_name}\nPublished/Seen: {iso_ts}\nURL: {url}"
                if self.fetch_body:
                    try:
                        raw = client.get(url).text
                        body = html_to_text(raw)[:15_000]
                        if len(body) > 250:
                            text = f"{title}\n\n{body}"
                    except Exception:
                        pass
                yield Document(
                    doc_id=f"gdelt:{year}:{seendate}:{idx}",
                    year=year,
                    timestamp=iso_ts,
                    source="gdelt",
                    domain=self.domain,
                    title=title,
                    text=text,
                    url=url,
                    causal_proof=f"gdelt-seendate:{seendate}",
                    token_count=estimate_tokens(text),
                )
                yielded += 1
