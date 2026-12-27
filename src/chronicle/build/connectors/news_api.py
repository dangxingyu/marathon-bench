"""Optional-key high-signal journalism & legal connectors (Guardian, NYT Archive, CourtListener)."""

from __future__ import annotations

import os
from typing import Iterator

from ..schema import ANCHOR_END, BASE_ERA_START, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient, html_to_text


class GuardianConnector(BaseConnector):
    """The Guardian Open Platform full-text news (1999-2026). Requires free GUARDIAN_API_KEY."""

    name = "guardian"
    domain = Domain.NEWS
    start_year = 1999
    end_year = ANCHOR_END
    causal_proof_kind = "guardian-web-publication-date"
    throughput_tier = "api"
    requires_api_key = "GUARDIAN_API_KEY"
    description = "The Guardian full-text historical journalism (1999-2026, free GUARDIAN_API_KEY)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        api_key = os.environ.get("GUARDIAN_API_KEY")
        if not api_key or not self.supports_year(year):
            return
        with PoliteHTTPClient(min_interval_sec=0.25) as client:
            resp = client.get(
                "https://content.guardianapis.com/search",
                params={
                    "api-key": api_key,
                    "from-date": f"{year}-01-01",
                    "to-date": f"{year}-12-31",
                    "show-fields": "bodyText,headline",
                    "page-size": min(limit, 50),
                },
            )
            for item in resp.json().get("response", {}).get("results", [])[:limit]:
                pub = item.get("webPublicationDate", "")
                if len(pub) < 4 or int(pub[:4]) != year:
                    continue
                fields = item.get("fields", {})
                title = (fields.get("headline") or item.get("webTitle") or "").strip()
                body = (fields.get("bodyText") or "").strip()
                if len(body) < 150:
                    continue
                text = f"{title}\n\n{body}"
                yield Document(
                    doc_id=f"guardian:{item.get('id')}",
                    year=year,
                    timestamp=pub,
                    source="the-guardian",
                    domain=self.domain,
                    title=title,
                    text=text,
                    url=item.get("webUrl") or "",
                    causal_proof=f"guardian-pub:{item.get('id')}:{pub}",
                    token_count=estimate_tokens(text),
                )


class NYTArchiveConnector(BaseConnector):
    """New York Times Archive API (1980-2026). Requires free NYT_API_KEY."""

    name = "nyt_archive"
    domain = Domain.NEWS
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "nyt-archive-pub-date"
    throughput_tier = "api"
    requires_api_key = "NYT_API_KEY"
    description = "New York Times Archive headlines & lead paragraphs (1980-2026, free NYT_API_KEY)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        api_key = os.environ.get("NYT_API_KEY")
        if not api_key or not self.supports_year(year):
            return
        yielded = 0
        with PoliteHTTPClient(min_interval_sec=1.0) as client:
            for month in (1, 4, 7, 10):
                if yielded >= limit:
                    break
                try:
                    resp = client.get(
                        f"https://api.nytimes.com/svc/archive/v1/{year}/{month}.json",
                        params={"api-key": api_key},
                    )
                    docs = resp.json().get("response", {}).get("docs", [])
                except Exception:
                    continue
                for item in docs:
                    if yielded >= limit:
                        break
                    pub = item.get("pub_date", "")
                    if len(pub) < 4 or int(pub[:4]) != year:
                        continue
                    headline = (item.get("headline") or {}).get("main") or ""
                    abstract = item.get("abstract") or ""
                    lead = item.get("lead_paragraph") or ""
                    body = "\n\n".join(x.strip() for x in (headline, abstract, lead) if x and x.strip())
                    if len(body) < 80:
                        continue
                    nyt_id = item.get("_id") or f"{year}-{month}-{yielded}"
                    yield Document(
                        doc_id=f"nyt:{nyt_id}",
                        year=year,
                        timestamp=pub,
                        source="nyt-archive",
                        domain=self.domain,
                        title=headline.strip(),
                        text=body,
                        url=item.get("web_url") or "",
                        causal_proof=f"nyt-archive:{nyt_id}:{pub}",
                        token_count=estimate_tokens(body),
                    )
                    yielded += 1


class CourtListenerConnector(BaseConnector):
    """FreeLaw CourtListener federal & state court opinions (1980-2026). Requires COURTLISTENER_API_KEY."""

    name = "courtlistener"
    domain = Domain.LAW
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "courtlistener-date-filed"
    throughput_tier = "api"
    requires_api_key = "COURTLISTENER_API_KEY"
    description = "FreeLaw CourtListener federal & state opinions (1980-2026, free COURTLISTENER_API_KEY)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        api_key = os.environ.get("COURTLISTENER_API_KEY")
        if not api_key or not self.supports_year(year):
            return
        with PoliteHTTPClient(min_interval_sec=0.3) as client:
            resp = client.get(
                "https://www.courtlistener.com/api/rest/v4/search/",
                params={
                    "type": "o",
                    "filed_after": f"{year}-01-01",
                    "filed_before": f"{year}-12-31",
                    "page_size": min(limit, 50),
                },
                headers={"Authorization": f"Token {api_key}"},
            )
            for item in resp.json().get("results", [])[:limit]:
                filed = item.get("dateFiled") or ""
                if len(filed) < 4 or int(filed[:4]) != year:
                    continue
                case_name = (item.get("caseName") or "").strip()
                snippet = html_to_text(item.get("snippet") or "")
                cid = item.get("cluster_id") or item.get("id")
                if not cid or not case_name:
                    continue
                text = f"{case_name} ({filed})\nCourt: {item.get('court', '')}\n\n{snippet}".strip()
                if len(text) < 80:
                    continue
                yield Document(
                    doc_id=f"courtlistener:{cid}",
                    year=year,
                    timestamp=f"{filed}T00:00:00Z",
                    source="courtlistener",
                    domain=self.domain,
                    title=case_name,
                    text=text,
                    url=f"https://www.courtlistener.com{item.get('absolute_url', '')}",
                    causal_proof=f"courtlistener-filed:{cid}:{filed}",
                    token_count=estimate_tokens(text),
                )
