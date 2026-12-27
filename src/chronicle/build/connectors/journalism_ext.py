"""Historical journalism, magazines & broadcast TV transcript connectors (TidBITS 1990+, Global Voices, GDELT TV, IA Magazines)."""

from __future__ import annotations

import hashlib
from typing import Iterator

from ..schema import ANCHOR_END, BASE_ERA_START, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient, html_to_text


class _WordPressRESTConnector(BaseConnector):
    """Reusable causally gated WordPress REST v2 connector (`after`/`before` strictly by `date_gmt`)."""

    wp_api_url: str
    source_tag: str
    domain = Domain.NEWS
    causal_proof_kind = "wp-date-gmt"
    throughput_tier = "api"
    native_precision = "second"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        with PoliteHTTPClient(min_interval_sec=0.35, timeout=25.0) as client:
            resp = client.get(
                self.wp_api_url,
                params={
                    "after": f"{year}-01-01T00:00:00",
                    "before": f"{year}-12-31T23:59:59",
                    "per_page": min(limit, 50),
                    "order": "asc",
                },
            )
            posts = resp.json() if isinstance(resp.json(), list) else []
            for post in posts[:limit]:
                pid = post.get("id")
                dt_gmt = str(post.get("date_gmt") or post.get("date") or "")
                if not pid or len(dt_gmt) < 19 or not dt_gmt[:4].isdigit() or int(dt_gmt[:4]) != year:
                    continue
                title = html_to_text((post.get("title") or {}).get("rendered") or "")
                body = html_to_text((post.get("content") or {}).get("rendered") or "")[:15_000]
                if not title or len(body) < 120:
                    continue
                iso_ts = dt_gmt[:19] + "Z"
                text = f"{title}\nPublished: {iso_ts}\n\n{body}"
                yield Document(
                    doc_id=f"{self.source_tag}:{pid}",
                    year=year,
                    timestamp=iso_ts,
                    source=self.source_tag,
                    domain=self.domain,
                    title=title,
                    text=text,
                    url=post.get("link") or "",
                    causal_proof=f"wp-date-gmt:{self.source_tag}:{pid}:{iso_ts}",
                    token_count=estimate_tokens(text),
                    time_precision="second",
                )


class TidBITSConnector(_WordPressRESTConnector):
    name = "tidbits"
    wp_api_url = "https://tidbits.com/wp-json/wp/v2/posts"
    source_tag = "tidbits"
    start_year = 1990
    end_year = ANCHOR_END
    description = "TidBITS 36-year computing & early-web journalism archive (1990-2026, WP REST)"


class GlobalVoicesConnector(_WordPressRESTConnector):
    name = "global_voices"
    wp_api_url = "https://globalvoices.org/wp-json/wp/v2/posts"
    source_tag = "global-voices"
    start_year = 2005
    end_year = ANCHOR_END
    description = "Global Voices CC-BY international citizen journalism (2005-2026, WP REST)"


class GDELTTVConnector(BaseConnector):
    """GDELT TV API 2.0 broadcast news transcripts (CNN, BBC, C-SPAN, MSNBC, FOX, 2009-2026, second-level)."""

    name = "gdelt_tv"
    domain = Domain.NEWS
    start_year = 2009
    end_year = ANCHOR_END
    causal_proof_kind = "gdelt-tv-clip-date"
    throughput_tier = "api"
    native_precision = "second"
    description = "GDELT TV API 2.0 broadcast news captions (CNN/BBC/CSPAN, 2009-2026, second-level)"

    def __init__(self, stations: list[str] | None = None) -> None:
        self.stations = stations or ["CNN", "BBCNEWS", "CSPAN"]

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        per_st = max(1, (limit + len(self.stations) - 1) // len(self.stations))
        with PoliteHTTPClient(min_interval_sec=0.5, timeout=25.0) as client:
            for st in self.stations:
                if yielded >= limit:
                    break
                try:
                    resp = client.get(
                        "https://api.gdeltproject.org/api/v2/tv/tv",
                        params={
                            "query": f"(economy OR technology OR government OR science) station:{st}",
                            "mode": "clipgallery",
                            "format": "json",
                            "maxrecords": min(per_st * 2, 25),
                            "startdatetime": f"{year}0101000000",
                            "enddatetime": f"{year}1231235959",
                        },
                    )
                    clips = resp.json().get("clips", [])
                except Exception:
                    continue
                for clip in clips:
                    if yielded >= limit:
                        break
                    dt = str(clip.get("date") or "")
                    snippet = (clip.get("snippet") or "").strip()
                    show = (clip.get("show") or st).strip()
                    if len(dt) < 15 or not dt[:4].isdigit() or int(dt[:4]) != year or len(snippet) < 40:
                        continue
                    if len(dt) >= 19 and dt[4] == "-" and dt[7] == "-":
                        iso_ts = dt[:19] + "Z"
                    else:
                        iso_ts = f"{dt[0:4]}-{dt[4:6]}-{dt[6:8]}T{dt[9:11]}:{dt[11:13]}:{dt[13:15]}Z"
                    cid = hashlib.sha1(f"{st}:{dt}:{snippet[:80]}".encode()).hexdigest()[:14]
                    title = f"[{st}] {show} ({iso_ts})"
                    text = f"TV News Broadcast Transcript — {st} / {show} at {iso_ts}\n\n{snippet}"
                    yield Document(
                        doc_id=f"gdelt_tv:{st}:{cid}",
                        year=year,
                        timestamp=iso_ts,
                        source=f"gdelt-tv-{st.lower()}",
                        domain=self.domain,
                        title=title,
                        text=text,
                        url=clip.get("preview_url") or "",
                        causal_proof=f"gdelt-tv:{st}:{dt}",
                        token_count=estimate_tokens(text),
                        time_precision="second",
                    )
                    yielded += 1


class IAMagazinesConnector(BaseConnector):
    """Internet Archive Computer Magazines OCR full-text (BYTE, Dr. Dobb's, InfoWorld, 1980-2005)."""

    name = "ia_magazines"
    domain = Domain.NEWS
    start_year = BASE_ERA_START
    end_year = 2005
    causal_proof_kind = "ia-magazine-cover-date"
    throughput_tier = "stream"
    native_precision = "month"
    description = "Internet Archive historical computer magazines OCR full text (BYTE, Dr. Dobb's, 1980-2005)"

    def __init__(self, max_chars: int = 20_000) -> None:
        self.max_chars = max_chars

    def fetch_year(self, year: int, limit: int = 5) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        with PoliteHTTPClient(min_interval_sec=0.5, timeout=30.0) as client:
            resp = client.get(
                "https://archive.org/advancedsearch.php",
                params={
                    "q": f"(collection:byte-magazine OR collection:dr_dobbs_journal OR collection:computermagazines) AND year:{year}",
                    "fl[]": ["identifier", "title", "date"],
                    "rows": min(limit * 3, 25),
                    "output": "json",
                },
            )
            for item in resp.json().get("response", {}).get("docs", []):
                if yielded >= limit:
                    break
                ident = item.get("identifier")
                title = str(item.get("title") or ident or "")
                raw_date = str(item.get("date") or f"{year}-06-15")
                if not ident or not raw_date[:4].isdigit() or int(raw_date[:4]) != year:
                    continue
                # Look up exact `*_djvu.txt` filename via IA metadata (filenames often differ from identifier)
                try:
                    files = client.get(f"https://archive.org/metadata/{ident}/files").json().get("result", [])
                    djvu_name = next(
                        (f["name"] for f in files if str(f.get("name", "")).endswith("_djvu.txt")),
                        f"{ident}_djvu.txt",
                    )
                    djvu_url = f"https://archive.org/download/{ident}/{djvu_name}"
                    raw_txt = client.get(djvu_url).text[: self.max_chars].strip()
                except Exception:
                    continue
                if len(raw_txt) < 300:
                    continue
                iso_date = raw_date[:10] if len(raw_date) >= 10 else f"{year:04d}-06-15"
                yield Document(
                    doc_id=f"ia_mag:{ident}",
                    year=year,
                    timestamp=f"{iso_date}T00:00:00Z",
                    source="ia-computer-magazines",
                    domain=self.domain,
                    title=title,
                    text=f"{title} ({iso_date})\n\n{raw_txt}",
                    url=f"https://archive.org/details/{ident}",
                    causal_proof=f"ia-djvu:{ident}:{iso_date}",
                    token_count=estimate_tokens(raw_txt),
                    time_precision="month",
                )
                yielded += 1
