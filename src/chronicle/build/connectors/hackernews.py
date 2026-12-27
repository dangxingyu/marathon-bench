"""Hacker News connector (2006-2026): tech stories & discussions via Algolia HN Search API."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterator

from ..schema import ANCHOR_END, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient, html_to_text

HN_ALGOLIA_URL = "https://hn.algolia.com/api/v1/search"


class HackerNewsConnector(BaseConnector):
    name = "hackernews"
    domain = Domain.FORUM
    start_year = 2006
    end_year = ANCHOR_END
    causal_proof_kind = "hn-created-at-unix"
    description = "Hacker News top stories & Ask HN threads (2006-2026) filtered by creation timestamp"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        start_ts = int(datetime(year, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp())
        end_ts = int(datetime(year, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp())

        with PoliteHTTPClient(min_interval_sec=0.25) as client:
            resp = client.get(
                HN_ALGOLIA_URL,
                params={
                    "tags": "story",
                    "numericFilters": f"created_at_i>={start_ts},created_at_i<={end_ts}",
                    "hitsPerPage": min(limit, 100),
                },
            )
            hits = resp.json().get("hits", [])
            for hit in hits[:limit]:
                obj_id = hit.get("objectID")
                created_at = hit.get("created_at", "")
                if not obj_id or len(created_at) < 4 or int(created_at[:4]) != year:
                    continue
                title = (hit.get("title") or "").strip()
                story_text = html_to_text(hit.get("story_text") or "")
                # Points and comment counts are as of the fetch, i.e. from the future: keep them out of the text
                # (audit 2026-12-21). The story text itself may still carry edits made within HN's 2-hour window.
                link = hit.get("url") or f"https://news.ycombinator.com/item?id={obj_id}"
                body = f"{title}\n\n{story_text}".strip() if story_text else f"{title} (HN story, link: {link})"
                yield Document(
                    doc_id=f"hn:{obj_id}",
                    year=year,
                    timestamp=created_at,
                    source="hackernews",
                    domain=self.domain,
                    title=title,
                    text=body,
                    url=f"https://news.ycombinator.com/item?id={obj_id}",
                    causal_proof=f"hn-created:{obj_id}:{created_at}",
                    token_count=estimate_tokens(body),
                )
