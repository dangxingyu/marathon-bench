"""Harvard Caselaw Access Project static archive connector (1980-2020): US Supreme Court opinions."""

from __future__ import annotations

import re
from typing import Iterator

from ..schema import BASE_ERA_START, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient

CAP_US_BASE = "https://static.case.law/us/"


class CaselawConnector(BaseConnector):
    """Streams public-domain US Supreme Court opinions from static.case.law/us/ (1980-2020)."""

    name = "caselaw"
    domain = Domain.LAW
    start_year = BASE_ERA_START
    end_year = 2020
    causal_proof_kind = "cap-decision-date"
    throughput_tier = "stream"
    native_precision = "day"
    description = "Harvard Caselaw Access Project US Supreme Court opinions (1980-2020, zero-auth)"

    def __init__(self, max_chars: int = 35_000) -> None:
        self.max_chars = max_chars
        self._volumes_cache: list[dict] | None = None

    def _get_volumes(self, client: PoliteHTTPClient) -> list[dict]:
        if self._volumes_cache is None:
            self._volumes_cache = client.get(f"{CAP_US_BASE}VolumesMetadata.json").json()
        return self._volumes_cache

    def _candidate_volumes(self, client: PoliteHTTPClient, year: int) -> list[str]:
        # Bound U.S. Reports volumes are typically published 0 to 6 years after the decision year
        vols = self._get_volumes(client)
        matched: list[str] = []
        for v in vols:
            py = v.get("publication_year")
            if isinstance(py, int) and year <= py <= year + 6:
                folder = str(v.get("volume_folder") or v.get("volume_number") or "")
                if folder:
                    matched.append(folder)
        return matched

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        with PoliteHTTPClient(min_interval_sec=0.12) as client:
            for vol in self._candidate_volumes(client, year):
                if yielded >= limit:
                    break
                try:
                    meta = client.get(f"{CAP_US_BASE}{vol}/CasesMetadata.json").json()
                except Exception:
                    continue
                if not isinstance(meta, list):
                    continue
                matching = [
                    c for c in meta
                    if str(c.get("decision_date") or "").startswith(f"{year}-")
                ]
                for case_meta in matching:
                    if yielded >= limit:
                        break
                    file_name = case_meta.get("file_name")
                    if not file_name:
                        continue
                    try:
                        case = client.get(f"{CAP_US_BASE}{vol}/cases/{file_name}.json").json()
                    except Exception:
                        continue
                    dec_date = str(case.get("decision_date") or "")
                    if not dec_date.startswith(f"{year}-"):
                        continue
                    name = (case.get("name") or case.get("name_abbreviation") or f"US-{vol}-{file_name}").strip()
                    opinions = case.get("casebody", {}).get("opinions", [])
                    body_parts = [
                        (op.get("text") or "").strip()
                        for op in opinions
                        if (op.get("text") or "").strip()
                    ]
                    if not body_parts:
                        continue
                    body = "\n\n".join(body_parts)[: self.max_chars]
                    body = re.sub(r"\n{3,}", "\n\n", body)
                    if len(body) < 200:
                        continue
                    cid = case.get("id") or f"{vol}-{file_name}"
                    text = f"{name} ({dec_date})\n\n{body}"
                    yield Document(
                        doc_id=f"caselaw:us:{cid}",
                        year=year,
                        timestamp=f"{dec_date}T00:00:00Z",
                        source="harvard-caselaw",
                        domain=self.domain,
                        title=name,
                        text=text,
                        url=f"https://static.case.law/us/{vol}/cases/{file_name}.json",
                        causal_proof=f"cap-decision:{cid}:{dec_date}",
                        token_count=estimate_tokens(text),
                    )
                    yielded += 1
