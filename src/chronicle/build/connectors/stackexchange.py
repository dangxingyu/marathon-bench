"""StackExchange connector (2008-2026): technical Q&A gated strictly by question creation_date."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterator

from ..schema import ANCHOR_END, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient, html_to_text

SE_API_URL = "https://api.stackexchange.com/2.3/questions"


class StackExchangeConnector(BaseConnector):
    name = "stackexchange"
    domain = Domain.CODE
    start_year = 2008
    end_year = ANCHOR_END
    causal_proof_kind = "stackexchange-creation-date"
    description = "StackOverflow / StackExchange technical Q&A (2008-2026) gated by creation_date"

    def __init__(self, site: str = "stackoverflow") -> None:
        self.site = site

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        start_ts = int(datetime(year, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp())
        end_ts = int(datetime(year, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp())

        with PoliteHTTPClient(min_interval_sec=0.35) as client:
            resp = client.get(
                SE_API_URL,
                params={
                    "site": self.site,
                    "fromdate": start_ts,
                    "todate": end_ts,
                    "order": "desc",
                    "sort": "votes",
                    "pagesize": min(limit, 100),
                    "filter": "withbody",
                },
            )
            items = resp.json().get("items", [])
            for item in items[:limit]:
                qid = item.get("question_id")
                cts = item.get("creation_date")
                if not qid or not cts:
                    continue
                dt = datetime.fromtimestamp(int(cts), tz=timezone.utc)
                if dt.year != year:
                    continue
                title = html_to_text(item.get("title") or "")
                body = html_to_text(item.get("body") or "")
                tags = ", ".join(item.get("tags", []))
                text = f"{title}\nTags: {tags}\n\n{body}".strip()
                if len(text) < 50:
                    continue
                yield Document(
                    doc_id=f"se:{self.site}:{qid}",
                    year=year,
                    timestamp=dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    source=f"stackexchange-{self.site}",
                    domain=self.domain,
                    title=title,
                    text=text,
                    url=item.get("link") or f"https://{self.site}.com/q/{qid}",
                    causal_proof=f"se-created:{self.site}:{qid}:{cts}",
                    token_count=estimate_tokens(text),
                )
