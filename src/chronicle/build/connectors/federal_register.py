"""US Federal Register connector (1994-2026): official laws, rules, economic & policy notices."""

from __future__ import annotations

from typing import Iterator

from ..schema import ANCHOR_END, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient

FEDREG_API_URL = "https://www.federalregister.gov/api/v1/documents.json"


class FederalRegisterConnector(BaseConnector):
    name = "federal_register"
    domain = Domain.POLICY
    start_year = 1994
    end_year = ANCHOR_END
    causal_proof_kind = "federal-register-publication-date"
    native_precision = "day"
    description = "US Federal Register rules, notices & executive orders (1994-2026)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        page = 1
        with PoliteHTTPClient(min_interval_sec=0.25) as client:
            while yielded < limit:
                resp = client.get(
                    FEDREG_API_URL,
                    params={
                        "conditions[publication_date][gte]": f"{year}-01-01",
                        "conditions[publication_date][lte]": f"{year}-12-31",
                        "per_page": min(50, max(limit * 2, 20)),
                        "page": page,
                        "order": "oldest",
                    },
                )
                results = resp.json().get("results", [])
                if not results:
                    break
                for item in results:
                    if yielded >= limit:
                        break
                    pdate = item.get("publication_date") or ""
                    if len(pdate) < 4 or int(pdate[:4]) != year:
                        continue
                    doc_num = item.get("document_number") or ""
                    title = (item.get("title") or "").strip()
                    abstract = (item.get("abstract") or "").strip()
                    excerpts = (item.get("excerpts") or "").strip()
                    body = abstract or excerpts
                    if not doc_num or len(body) < 80:
                        continue
                    agencies = ", ".join(
                        a.get("name", "") for a in item.get("agencies", []) if a.get("name")
                    )
                    text = f"{title}\nAgencies: {agencies}\n\n{body}" if agencies else f"{title}\n\n{body}"
                    yield Document(
                        doc_id=f"fedreg:{doc_num}",
                        year=year,
                        timestamp=f"{pdate}T00:00:00Z",
                        source="federal-register",
                        domain=self.domain,
                        title=title,
                        text=text,
                        url=item.get("html_url") or "",
                        causal_proof=f"fedreg-pub:{doc_num}:{pdate}",
                        token_count=estimate_tokens(text),
                    )
                    yielded += 1
                page += 1
                if page > 5:
                    break
