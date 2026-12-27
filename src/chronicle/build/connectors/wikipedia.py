"""Wikipedia Historical Revision connector (2001-2026): exact article text as of Dec 31 of `year`."""

from __future__ import annotations

import re
from typing import Iterator

from ..schema import ANCHOR_END, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient

WIKI_API_URL = "https://en.wikipedia.org/w/api.php"

DEFAULT_WIKI_TITLES = [
    "Artificial intelligence",
    "Machine learning",
    "Internet",
    "World Wide Web",
    "Linux",
    "Quantum computing",
    "Climate change",
    "Genome",
    "Space exploration",
    "Cryptocurrency",
    "Neural network",
    "United States",
    "China",
    "European Union",
    "Stock market",
]


def _strip_wikitext(raw: str) -> str:
    """Lightweight wikitext -> clean prose cleaner."""
    text = re.sub(r"<!--.*?-->", " ", raw, flags=re.DOTALL)
    text = re.sub(r"<ref[^>]*>.*?</ref>", " ", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    # Remove simple templates {{...}} (non-nested pass x2)
    for _ in range(2):
        text = re.sub(r"\{\{[^{}]*\}\}", " ", text)
    # [[Target|Label]] -> Label, [[Target]] -> Target
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", text)
    text = re.sub(r"={2,}\s*(.*?)\s*={2,}", r"\n\1\n", text)
    text = re.sub(r"'{2,}", "", text)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line and not line.startswith("|") and not line.startswith("!"))


class WikipediaRevisionConnector(BaseConnector):
    name = "wikipedia"
    domain = Domain.WIKI
    start_year = 2001
    end_year = ANCHOR_END
    causal_proof_kind = "wikipedia-revid-timestamp"
    description = "English Wikipedia exact historical revisions (2001-2026) as of Dec 31 of each year"

    def __init__(self, titles: list[str] | None = None, max_chars: int = 25_000) -> None:
        self.titles = titles or DEFAULT_WIKI_TITLES
        self.max_chars = max_chars

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        # Strictly request the latest revision ON OR BEFORE Dec 31 23:59:59 of `year`
        cutoff = f"{year:04d}-12-31T23:59:59Z"
        with PoliteHTTPClient(min_interval_sec=0.3) as client:
            for title in self.titles:
                if yielded >= limit:
                    break
                try:
                    resp = client.get(
                        WIKI_API_URL,
                        params={
                            "action": "query",
                            "format": "json",
                            "formatversion": "2",
                            "titles": title,
                            "prop": "revisions",
                            "rvprop": "ids|timestamp|content",
                            "rvslots": "main",
                            "rvstart": cutoff,
                            "rvdir": "older",
                            "rvlimit": 1,
                        },
                    )
                    pages = resp.json().get("query", {}).get("pages", [])
                except Exception:
                    continue
                if not pages or "revisions" not in pages[0]:
                    continue

                rev = pages[0]["revisions"][0]
                rev_ts = rev.get("timestamp", "")
                rev_id = rev.get("revid")
                if not rev_ts or int(rev_ts[:4]) > year:
                    continue
                # Only emit if the revision actually occurred in `year` (avoids duplicating unchanged pages)
                if int(rev_ts[:4]) != year:
                    continue

                raw_content = rev.get("slots", {}).get("main", {}).get("content", "")
                cleaned = _strip_wikitext(raw_content)[: self.max_chars]
                if len(cleaned) < 100:
                    continue

                yield Document(
                    doc_id=f"wiki:{pages[0].get('pageid')}:rev{rev_id}",
                    year=year,
                    timestamp=rev_ts,
                    source="wikipedia",
                    domain=self.domain,
                    title=f"{title} (Wikipedia as of {year})",
                    text=cleaned,
                    url=f"https://en.wikipedia.org/w/index.php?oldid={rev_id}",
                    causal_proof=f"wikipedia-revid:{rev_id}:{rev_ts}",
                    token_count=estimate_tokens(cleaned),
                )
                yielded += 1
