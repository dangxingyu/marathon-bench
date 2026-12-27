"""arXiv connector (1991-2026): scientific preprints, available from their public announcement.

A paper is not public when it is submitted: arXiv announces new submissions in a batch at 20:00 US Eastern on
Sunday-Thursday, covering everything received before the 14:00 Eastern deadline of the previous business day. The API's
`published` field is the v1 submission time, so stamping by it unlocked papers 0.5-4 days early. This connector stamps
each document at the announcement that made its text public. The API returns the title and abstract of the LATEST
version, so the stamp uses the announcement after `updated` (the latest version's submission), not after v1.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import date, datetime, time, timedelta, timezone
from typing import Iterator
from zoneinfo import ZoneInfo

from ..schema import ANCHOR_END, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
ET_ZONE = ZoneInfo("America/New_York")
DEADLINE = time(14, 0)  # current deadline; earlier years used 16:00, so 14:00 is conservative (announces later or same)
ANNOUNCE = time(20, 0)


def _no_announcement(d: date) -> bool:
    """Days without an announcement: Friday, Saturday, and conservative holiday closures.

    arXiv skips announcements on some US holidays and over the year-end break; the exact list changes by year, so treat
    Dec 24 - Jan 1, July 4, and US Thanksgiving (fourth Thursday of November) as closed. Skipping a day that actually had
    an announcement only makes the stamp later, which is safe.
    """
    if d.weekday() in (4, 5):
        return True
    if (d.month == 12 and d.day >= 24) or (d.month == 1 and d.day == 1) or (d.month == 7 and d.day == 4):
        return True
    if d.month == 11 and d.weekday() == 3 and 22 <= d.day <= 28:
        return True
    return False


def announcement_utc(submitted: datetime) -> datetime:
    """Return the conservative UTC time at which a submission made at `submitted` (aware datetime) became public."""
    local = submitted.astimezone(ET_ZONE)
    d = local.date()
    # First business-day deadline strictly after the submission.
    if local.time() >= DEADLINE or d.weekday() >= 5:
        d += timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    # Announced at 20:00 on the deadline day (Mon-Thu); Friday's batch is announced on Sunday. Then skip closures.
    ann = d if d.weekday() != 4 else d + timedelta(days=2)
    while _no_announcement(ann):
        ann += timedelta(days=1)
    return datetime.combine(ann, ANNOUNCE, tzinfo=ET_ZONE).astimezone(timezone.utc)


def _parse_utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)


class ArxivConnector(BaseConnector):
    name = "arxiv"
    domain = Domain.SCIENCE
    start_year = 1991
    end_year = ANCHOR_END
    causal_proof_kind = "arxiv-announcement-of-latest-version"
    description = "arXiv scientific preprints (1991-2026) gated by the public announcement of the returned version"

    def __init__(self, categories: list[str] | None = None) -> None:
        self.categories = categories or ["cs.AI", "cs.LG", "hep-th", "quant-ph", "math.CO"]

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        cat_query = " OR ".join(f"cat:{c}" for c in self.categories)
        query = f"({cat_query}) AND submittedDate:[{year}01010000 TO {year}12312359]"
        # arXiv API recommends ~3s between requests for bulk; 1s is safe for single-year queries
        with PoliteHTTPClient(min_interval_sec=1.0) as client:
            resp = client.get(
                ARXIV_API_URL,
                params={
                    "search_query": query,
                    "start": 0,
                    "max_results": limit,
                    "sortBy": "submittedDate",
                    "sortOrder": "ascending",
                },
            )
            root = ET.fromstring(resp.content)
            for entry in root.findall("atom:entry", ATOM_NS):
                id_el = entry.find("atom:id", ATOM_NS)
                title_el = entry.find("atom:title", ATOM_NS)
                summary_el = entry.find("atom:summary", ATOM_NS)
                published_el = entry.find("atom:published", ATOM_NS)
                updated_el = entry.find("atom:updated", ATOM_NS)
                if id_el is None or published_el is None or summary_el is None:
                    continue
                pub = (published_el.text or "").strip()
                upd = ((updated_el.text if updated_el is not None else None) or pub).strip()
                try:
                    avail = announcement_utc(max(_parse_utc(pub), _parse_utc(upd)))
                except ValueError:
                    continue
                if avail.year != year:
                    # Became public (in this text version) in a later year: it belongs to that year's slice.
                    continue
                avail_iso = avail.strftime("%Y-%m-%dT%H:%M:%SZ")
                url = (id_el.text or "").strip()
                arxiv_id = (
                    url.split("/abs/", 1)[-1].replace("/", "_")
                    if "/abs/" in url
                    else url.rsplit("/", 1)[-1]
                )
                title = " ".join((title_el.text or arxiv_id).split()) if title_el is not None else arxiv_id
                summary = " ".join((summary_el.text or "").split())
                text = f"{title}\n\n{summary}"
                yield Document(
                    doc_id=f"arxiv:{arxiv_id}",
                    year=year,
                    timestamp=avail_iso,
                    source="arxiv",
                    domain=self.domain,
                    title=title,
                    text=text,
                    url=url,
                    causal_proof=f"arxiv-announced:{arxiv_id}:submitted={pub}:updated={upd}:public={avail_iso}",
                    token_count=estimate_tokens(text),
                )
