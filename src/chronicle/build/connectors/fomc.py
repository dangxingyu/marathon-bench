"""US Federal Reserve FOMC connector (1980-2026): official monetary policy statements & minutes."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta
from typing import Iterator
from urllib.parse import urljoin

from ..schema import ANCHOR_END, BASE_ERA_START, Document, Domain, estimate_tokens
from ..temporal import TimePrecision
from .base import BaseConnector, PoliteHTTPClient, html_to_text

FED_BASE = "https://www.federalreserve.gov"
_HREF_RE = re.compile(r'href=["\']([^"\']+\.(?:htm|html|txt))["\']', re.IGNORECASE)
_RELEASED_RE = re.compile(r"Released\s+([A-Z][a-z]+)\.?\s+(\d{1,2}),\s+(\d{4})")
# Pages published with a multi-year lag (memos, Tealbook/Greenbook/Bluebook material, transcripts). Their URL carries
# the meeting year, so stamping them by URL would unlock them years early. The connector skips them.
_LAGGED_RE = re.compile(r"memo|tealbook|greenbook|bluebook|transcript|meeting\.|material|confcall|ropa|moa", re.I)
# Conservative fallbacks when an index page gives no release date for a set of minutes. Since Dec 2004 minutes are
# released three weeks after the decision (occasionally a day or two earlier); before that, a few days after the next
# meeting (up to about eight weeks later).
MINUTES_FALLBACK_DAYS_SINCE_2005 = 23
MINUTES_FALLBACK_DAYS_BEFORE_2005 = 90


def _is_minutes(url: str) -> bool:
    low = url.lower()
    return "minutes" in low or low.endswith("min.htm")


def minutes_release_date(html: str, href: str, meeting: datetime) -> tuple[datetime, str]:
    """Return (release date, basis) for the minutes linked by `href` on a Fed index page.

    The calendar and historical pages print "(Released Month D, YYYY)" next to each minutes link. Take the nearest such
    phrase within 500 characters whose date is plausible (on or after the meeting, at most 120 days later). If none is
    found, fall back to a conservative lag from the meeting date.
    """
    best: tuple[int, datetime] | None = None
    for pos in [m.start() for m in re.finditer(re.escape(href), html)]:
        lo, hi = max(0, pos - 500), pos + 500
        for m in _RELEASED_RE.finditer(html, lo, hi):
            try:
                rel = datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3)}", "%B %d %Y")
            except ValueError:
                continue
            if not (meeting <= rel <= meeting + timedelta(days=120)):
                continue
            dist = abs(m.start() - pos)
            if best is None or dist < best[0]:
                best = (dist, rel)
    if best is not None:
        return best[1], "index-released"
    lag = MINUTES_FALLBACK_DAYS_SINCE_2005 if meeting.year >= 2005 else MINUTES_FALLBACK_DAYS_BEFORE_2005
    return meeting + timedelta(days=lag), f"fallback+{lag}d"


class FOMCConnector(BaseConnector):
    """Fetches official Federal Reserve FOMC statements, minutes & transcripts (1980-2026)."""

    name = "fomc"
    domain = Domain.FINANCE
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "fed-fomc-release-date"
    throughput_tier = "api"
    description = "Federal Reserve FOMC monetary policy statements & minutes (1980-2026)"

    def __init__(self, max_chars: int = 35_000) -> None:
        self.max_chars = max_chars

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        index_urls = [
            f"{FED_BASE}/monetarypolicy/fomchistorical{year}.htm",
            f"{FED_BASE}/monetarypolicy/fomccalendars.htm",
        ]
        yielded = 0
        seen_urls: set[str] = set()
        year_str = str(year)

        with PoliteHTTPClient(min_interval_sec=0.3) as client:
            for idx_url in index_urls:
                if yielded >= limit:
                    break
                try:
                    html = client.get(idx_url).text
                except Exception:
                    continue

                for m in _HREF_RE.finditer(html):
                    if yielded >= limit:
                        break
                    href = m.group(1)
                    if year_str not in href:
                        continue
                    low = href.lower()
                    if not any(k in low for k in ("fomc", "monetary", "minutes", "press", "statement", "beige")):
                        continue
                    if _LAGGED_RE.search(href):
                        continue
                    full_url = urljoin(idx_url, href)
                    if full_url in seen_urls or not full_url.startswith(FED_BASE):
                        continue
                    seen_urls.add(full_url)

                    # Extract exact YYYYMMDD date from URL if available; mark fallback explicitly as year precision
                    dm = re.search(rf"({year_str})(\d{{2}})(\d{{2}})", full_url)
                    prec: TimePrecision = "year"
                    iso_date = f"{year_str}-06-15"
                    basis = "url-year"
                    if dm:
                        try:
                            url_day = datetime(int(dm.group(1)), int(dm.group(2)), int(dm.group(3)))
                            iso_date = f"{dm.group(1)}-{dm.group(2)}-{dm.group(3)}"
                            prec = "day"
                            basis = "url-date"
                            # Minutes URLs carry the MEETING date; the minutes became public weeks later.
                            if _is_minutes(full_url):
                                rel, basis = minutes_release_date(html, href, url_day)
                                iso_date = rel.strftime("%Y-%m-%d")
                        except ValueError:
                            pass
                    elif _is_minutes(full_url):
                        # Minutes with no date in the URL: availability unknown within the year; keep year precision
                        # (end of year), which is conservative for minutes released within the meeting year.
                        basis = "url-year"
                    if int(iso_date[:4]) != year:
                        # Released in a later year (e.g. December minutes): it belongs to that year's slice.
                        continue

                    try:
                        doc_resp = client.get(full_url)
                        text = html_to_text(doc_resp.text)[: self.max_chars]
                    except Exception:
                        continue
                    if len(text) < 250:
                        continue

                    title = text.splitlines()[0][:140]
                    slug = full_url.rsplit("/", 1)[-1]
                    url_hash = hashlib.sha1(full_url.encode("utf-8")).hexdigest()[:8]
                    yield Document(
                        doc_id=f"fomc:{year}:{iso_date}:{url_hash}",
                        year=year,
                        timestamp=f"{iso_date}T14:00:00Z",
                        source="federal-reserve-fomc",
                        domain=self.domain,
                        title=title,
                        text=text,
                        url=full_url,
                        causal_proof=f"fomc-release:{slug}:{iso_date}:{basis}",
                        token_count=estimate_tokens(text),
                        time_precision=prec,
                    )
                    yielded += 1
