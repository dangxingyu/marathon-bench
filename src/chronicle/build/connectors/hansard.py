"""UK Parliament Hansard connector (1980-2026): verbatim legislative & policy debates."""

from __future__ import annotations

from typing import Iterator

from ..schema import ANCHOR_END, BASE_ERA_START, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient, html_to_text

HANSARD_SEARCH_URL = "https://hansard-api.parliament.uk/search/debates.json"
HANSARD_DEBATE_URL = "https://hansard-api.parliament.uk/debates/debate/{ext_id}.json"


class HansardConnector(BaseConnector):
    """Fetches verbatim UK Parliament Hansard debates strictly gated by SittingDate (1980-2026)."""

    name = "hansard"
    domain = Domain.POLICY
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "hansard-sitting-date"
    throughput_tier = "api"
    native_precision = "day"
    description = "UK Parliament Hansard verbatim legislative & economic debates (1980-2026)"

    def __init__(self, max_chars: int = 30_000) -> None:
        self.max_chars = max_chars

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        with PoliteHTTPClient(min_interval_sec=0.3) as client:
            resp = client.get(
                HANSARD_SEARCH_URL,
                params={
                    "queryParameters.startDate": f"{year}-01-01",
                    "queryParameters.endDate": f"{year}-12-31",
                    "queryParameters.take": min(limit * 3, 50),
                },
            )
            results = resp.json().get("Results", [])
            for item in results:
                if yielded >= limit:
                    break
                ext_id = item.get("DebateSectionExtId")
                sitting_date = item.get("SittingDate", "")
                title = (item.get("Title") or "").strip()
                house = item.get("House") or "Parliament"
                if not ext_id or len(sitting_date) < 4 or int(sitting_date[:4]) != year:
                    continue

                # Fetch full debate contributions
                speeches: list[str] = []
                try:
                    d_resp = client.get(HANSARD_DEBATE_URL.format(ext_id=ext_id)).json()
                    for entry in d_resp.get("Items", []):
                        speaker = entry.get("AttributedTo") or ""
                        val = html_to_text(entry.get("Value") or "")
                        if val:
                            speeches.append(f"{speaker}: {val}" if speaker else val)
                except Exception:
                    pass

                body = "\n\n".join(speeches)[: self.max_chars].strip()
                if len(body) < 120:
                    continue
                date_part = sitting_date[:10]
                text = f"UK Parliament ({house}) — {title} ({date_part})\n\n{body}"
                yield Document(
                    doc_id=f"hansard:{ext_id}",
                    year=year,
                    timestamp=f"{date_part}T12:00:00Z",
                    source="uk-hansard",
                    domain=self.domain,
                    title=f"{title} ({house}, {date_part})",
                    text=text,
                    url=f"https://hansard.parliament.uk/{house.lower()}/{date_part}/debates/{ext_id}",
                    causal_proof=f"hansard-sitting:{ext_id}:{date_part}",
                    token_count=estimate_tokens(text),
                )
                yielded += 1
