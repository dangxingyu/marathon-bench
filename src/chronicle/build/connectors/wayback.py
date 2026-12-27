"""Internet Archive Wayback Machine connector (1996-2026): raw historical web snapshots."""

from __future__ import annotations

from typing import Iterator

from ..schema import ANCHOR_END, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient, html_to_text

WAYBACK_CDX_URL = "https://web.archive.org/cdx/search/cdx"

DEFAULT_SEED_DOMAINS = [
    # News & Journalism
    "news.bbc.co.uk/*",
    "www.cnn.com/*",
    "www.reuters.com/*",
    "www.nytimes.com/*",
    "www.economist.com/*",
    "www.theguardian.com/*",
    "www.npr.org/*",
    # Tech, Computing & Early Web Culture
    "slashdot.org/*",
    "www.wired.com/*",
    "arstechnica.com/*",
    "techcrunch.com/*",
    "www.cnet.com/*",
    "www.theregister.co.uk/*",
    "lwn.net/*",
    "paulgraham.com/*",
    "www.joelonsoftware.com/*",
    "daringfireball.net/*",
    # Standards, Open Source & Engineering
    "www.w3.org/*",
    "www.ietf.org/*",
    "www.kernel.org/*",
    "www.python.org/*",
    "www.debian.org/*",
    "www.gnu.org/*",
    "www.apache.org/*",
    # Science, Academia & Reference
    "www.nature.com/*",
    "www.sciencemag.org/*",
    "www.mit.edu/*",
    "www.stanford.edu/*",
    "www.nasa.gov/*",
    "www.cern.ch/*",
    # Finance, Policy & Macroeconomics
    "www.federalreserve.gov/*",
    "www.imf.org/*",
    "www.worldbank.org/*",
    "www.sec.gov/*",
]


class WaybackConnector(BaseConnector):
    name = "wayback"
    domain = Domain.WEB
    start_year = 1996
    end_year = ANCHOR_END
    causal_proof_kind = "wayback-cdx-capture-timestamp"
    description = "Internet Archive Wayback Machine raw HTML snapshots (1996-2026) via CDX + id_ replay"

    def __init__(
        self,
        seed_patterns: list[str] | None = None,
        min_chars: int = 200,
        max_chars: int = 20_000,
    ) -> None:
        self.seed_patterns = seed_patterns or DEFAULT_SEED_DOMAINS
        self.min_chars = min_chars
        self.max_chars = max_chars

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        per_seed = max(1, (limit + len(self.seed_patterns) - 1) // len(self.seed_patterns))

        with PoliteHTTPClient(min_interval_sec=0.8, timeout=30.0) as client:
            for pattern in self.seed_patterns:
                if yielded >= limit:
                    break
                try:
                    resp = client.get(
                        WAYBACK_CDX_URL,
                        params={
                            "url": pattern,
                            "from": f"{year}0101000000",
                            "to": f"{year}1231235959",
                            "output": "json",
                            "filter": ["statuscode:200", "mimetype:text/html"],
                            "collapse": "urlkey",
                            "limit": per_seed * 2,
                        },
                    )
                    rows = resp.json()
                except Exception:
                    continue

                if not rows or len(rows) < 2:
                    continue
                headers = rows[0]
                for row in rows[1:]:
                    if yielded >= limit:
                        break
                    rec = dict(zip(headers, row))
                    ts = rec.get("timestamp", "")
                    orig_url = rec.get("original", "")
                    digest = rec.get("digest", "")
                    if len(ts) < 14 or int(ts[:4]) != year or not orig_url:
                        continue

                    # `id_` fetches the exact raw archived bytes without Wayback's modern toolbar
                    replay_url = f"https://web.archive.org/web/{ts}id_/{orig_url}"
                    try:
                        page_resp = client.get(replay_url)
                        text = html_to_text(page_resp.text)[: self.max_chars]
                    except Exception:
                        continue
                    if len(text) < self.min_chars:
                        continue

                    iso_ts = f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]}T{ts[8:10]}:{ts[10:12]}:{ts[12:14]}Z"
                    title = text.splitlines()[0][:140]
                    yield Document(
                        doc_id=f"wayback:{ts}:{digest[:12]}",
                        year=year,
                        timestamp=iso_ts,
                        source="wayback",
                        domain=self.domain,
                        title=title,
                        text=text,
                        url=orig_url,
                        causal_proof=f"wayback-cdx:{ts}:{digest}",
                        token_count=estimate_tokens(text),
                    )
                    yielded += 1
