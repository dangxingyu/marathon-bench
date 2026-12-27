"""Internet Archive Historical Collections / Usenet connector (1980-2005)."""

from __future__ import annotations

from typing import Iterator

from ..schema import BASE_ERA_START, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient

IA_SEARCH_URL = "https://archive.org/advancedsearch.php"


class InternetArchiveUsenetConnector(BaseConnector):
    name = "ia_usenet"
    domain = Domain.FORUM
    start_year = BASE_ERA_START
    end_year = 2005
    causal_proof_kind = "internet-archive-item-year"
    native_precision = "year"
    description = "Internet Archive historical Usenet / early computing texts (1980-2005)"

    def __init__(self, collections: list[str] | None = None) -> None:
        self.collections = collections or ["usenet", "computermagazines", "folkscanomy_computer"]

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        coll_clause = " OR ".join(f"collection:{c}" for c in self.collections)
        query = f"({coll_clause}) AND year:{year} AND mediatype:texts"
        with PoliteHTTPClient(min_interval_sec=0.5) as client:
            resp = client.get(
                IA_SEARCH_URL,
                params={
                    "q": query,
                    "fl[]": ["identifier", "title", "description", "date", "year", "collection"],
                    "rows": limit,
                    "page": 1,
                    "output": "json",
                },
            )
            docs = resp.json().get("response", {}).get("docs", [])
            for item in docs:
                ident = item.get("identifier")
                if not ident:
                    continue
                item_year = item.get("year")
                try:
                    y_int = int(str(item_year)[:4])
                except (TypeError, ValueError):
                    continue
                if y_int != year:
                    continue
                title = item.get("title") or ident
                if isinstance(title, list):
                    title = " ".join(str(x) for x in title)
                desc = item.get("description") or ""
                if isinstance(desc, list):
                    desc = "\n".join(str(x) for x in desc)
                text = f"{title}\n\n{desc}".strip()
                if len(text) < 20:
                    continue
                date_str = str(item.get("date") or f"{year:04d}-01-01T00:00:00Z")
                if len(date_str) == 4:
                    date_str = f"{date_str}-01-01T00:00:00Z"
                elif len(date_str) == 10:
                    date_str = f"{date_str}T00:00:00Z"

                yield Document(
                    doc_id=f"ia:{ident}",
                    year=year,
                    timestamp=date_str,
                    source="internet-archive",
                    domain=self.domain,
                    title=str(title),
                    text=text,
                    url=f"https://archive.org/details/{ident}",
                    causal_proof=f"ia-item:{ident}:{year}",
                    token_count=estimate_tokens(text),
                )
