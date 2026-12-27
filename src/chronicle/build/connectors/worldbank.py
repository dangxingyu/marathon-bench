"""World Bank Open Documents & Economic Reports connector (1980-2026)."""

from __future__ import annotations

from typing import Iterator

from ..schema import ANCHOR_END, BASE_ERA_START, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient

WORLDBANK_API_URL = "https://search.worldbank.org/api/v2/wds"


class WorldBankConnector(BaseConnector):
    """Fetches global macroeconomic, policy & development reports from World Bank API (1980-2026)."""

    name = "worldbank"
    domain = Domain.FINANCE
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "worldbank-docdt"
    throughput_tier = "api"
    native_precision = "day"
    description = "World Bank economic & country development reports (1980-2026, zero-auth)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        with PoliteHTTPClient(min_interval_sec=0.3) as client:
            resp = client.get(
                WORLDBANK_API_URL,
                params={
                    "format": "json",
                    "strdate": f"{year}-01-01",
                    "enddate": f"{year}-12-31",
                    "lang_exact": "English",
                    "rows": min(limit * 3, 50),
                },
            )
            docs = resp.json().get("documents", {})
            for key, item in docs.items():
                if yielded >= limit or not isinstance(item, dict) or key == "facets":
                    continue
                docdt = str(item.get("docdt") or "")
                if len(docdt) < 4 or int(docdt[:4]) != year:
                    continue
                title = (item.get("display_title") or "").strip()
                abstract_obj = item.get("abstracts") or {}
                abstract = abstract_obj.get("cdata!", "") if isinstance(abstract_obj, dict) else str(abstract_obj)
                abstract = " ".join(abstract.split())
                if not title or len(abstract) < 80:
                    continue
                country = item.get("count") or ""
                doc_type = item.get("docty") or "Report"
                text = f"{title}\nCountry/Region: {country} | Type: {doc_type}\n\n{abstract}"
                doc_id = str(item.get("id") or key)
                yield Document(
                    doc_id=f"worldbank:{doc_id}",
                    year=year,
                    timestamp=docdt if "T" in docdt else f"{year:04d}-06-15T00:00:00Z",
                    source="worldbank",
                    domain=self.domain,
                    title=title,
                    text=text,
                    url=item.get("url") or f"https://documents.worldbank.org/en/publication/documents-reports/documentdetail/{doc_id}",
                    causal_proof=f"worldbank-docdt:{doc_id}:{docdt}",
                    token_count=estimate_tokens(text),
                )
                yielded += 1
