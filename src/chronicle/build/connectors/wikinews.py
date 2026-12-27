"""Wikinews connector (2004-2026): open-license historical news articles gated by publication year."""

from __future__ import annotations

from typing import Iterator

from ..schema import ANCHOR_END, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient
from .wikipedia import _strip_wikitext

WIKINEWS_API_URL = "https://en.wikinews.org/w/api.php"


class WikinewsConnector(BaseConnector):
    name = "wikinews"
    domain = Domain.NEWS
    start_year = 2004
    end_year = ANCHOR_END
    causal_proof_kind = "wikinews-revision-timestamp"
    description = "English Wikinews open-license historical news articles (2004-2026)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        cutoff = f"{year:04d}-12-31T23:59:59Z"
        with PoliteHTTPClient(min_interval_sec=0.3) as client:
            # Find published Wikinews articles referencing `year`, then strictly gate by `rvstart` revision timestamp
            search_resp = client.get(
                WIKINEWS_API_URL,
                params={
                    "action": "query",
                    "format": "json",
                    "formatversion": "2",
                    "list": "search",
                    "srsearch": f'incategory:Published "{year}"',
                    "srnamespace": 0,
                    "srlimit": min(limit * 3, 50),
                },
            )
            members = search_resp.json().get("query", {}).get("search", [])
            for m in members:
                if yielded >= limit:
                    break
                title = m.get("title", "")
                if not title:
                    continue
                try:
                    rev_resp = client.get(
                        WIKINEWS_API_URL,
                        params={
                            "action": "query",
                            "format": "json",
                            "formatversion": "2",
                            "titles": title,
                            "prop": "revisions",
                            "rvprop": "ids|timestamp|content",
                            "rvslots": "main",
                            "rvstart": cutoff,
                            "rvdir": "older",
                            "rvlimit": 1,
                        },
                    )
                    pages = rev_resp.json().get("query", {}).get("pages", [])
                except Exception:
                    continue
                if not pages or "revisions" not in pages[0]:
                    continue
                rev = pages[0]["revisions"][0]
                rev_ts = rev.get("timestamp", "")
                rev_id = rev.get("revid")
                if not rev_ts or int(rev_ts[:4]) != year:
                    continue
                raw = rev.get("slots", {}).get("main", {}).get("content", "")
                cleaned = _strip_wikitext(raw)
                if len(cleaned) < 120:
                    continue
                yield Document(
                    doc_id=f"wikinews:{pages[0].get('pageid')}:rev{rev_id}",
                    year=year,
                    timestamp=rev_ts,
                    source="wikinews",
                    domain=self.domain,
                    title=title,
                    text=f"{title}\n\n{cleaned}",
                    url=f"https://en.wikinews.org/w/index.php?oldid={rev_id}",
                    causal_proof=f"wikinews-rev:{rev_id}:{rev_ts}",
                    token_count=estimate_tokens(cleaned),
                )
                yielded += 1
