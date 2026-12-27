"""Historical Reddit connector via Arctic Shift API (2005-2026): exact second-level social & tech discourse."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterator

from ..schema import ANCHOR_END, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient

ARCTIC_SHIFT_POSTS_URL = "https://arctic-shift.photon-reddit.com/api/posts/search"

DEFAULT_SUBREDDITS = [
    "technology",
    "science",
    "worldnews",
    "programming",
    "economics",
    "MachineLearning",
]


class RedditArcticConnector(BaseConnector):
    """Fetches historical Reddit posts with exact Unix `created_utc` timestamps (2005-2026, zero-auth)."""

    name = "reddit"
    domain = Domain.FORUM
    start_year = 2005
    end_year = ANCHOR_END
    causal_proof_kind = "reddit-created-utc"
    throughput_tier = "stream"
    native_precision = "second"
    description = "Historical Reddit posts across tech/science/worldnews/econ (2005-2026) via Arctic Shift"

    def __init__(self, subreddits: list[str] | None = None, max_chars: int = 12_000) -> None:
        self.subreddits = subreddits or DEFAULT_SUBREDDITS
        self.max_chars = max_chars

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        per_sub = max(1, (limit + len(self.subreddits) - 1) // len(self.subreddits))
        with PoliteHTTPClient(min_interval_sec=0.35, timeout=20.0) as client:
            for sub in self.subreddits:
                if yielded >= limit:
                    break
                try:
                    resp = client.get(
                        ARCTIC_SHIFT_POSTS_URL,
                        params={
                            "subreddit": sub,
                            "after": f"{year}-01-01",
                            "before": f"{year}-12-31",
                            "limit": min(per_sub * 2, 100),
                        },
                    )
                    posts = resp.json().get("data", [])
                except Exception:
                    continue

                for post in posts:
                    if yielded >= limit:
                        break
                    pid = post.get("id")
                    cts = post.get("created_utc")
                    title = (post.get("title") or "").strip()
                    if not pid or not cts or not title:
                        continue
                    dt = datetime.fromtimestamp(int(cts), tz=timezone.utc)
                    if dt.year != year:
                        continue
                    selftext = (post.get("selftext") or "").strip()
                    if selftext in ("[removed]", "[deleted]"):
                        selftext = ""
                    link = post.get("url") or ""
                    body = f"r/{sub}: {title}\n\n{selftext}".strip() if selftext else (
                        f"r/{sub}: {title} (link: {link})"  # no score: it is as of the dump, not the post
                    )
                    body = body[: self.max_chars]
                    if len(body) < 40:
                        continue
                    iso_ts = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                    yield Document(
                        doc_id=f"reddit:{sub}:{pid}",
                        year=year,
                        timestamp=iso_ts,
                        source=f"reddit-r/{sub}",
                        domain=self.domain,
                        title=f"[r/{sub}] {title}",
                        text=body,
                        url=f"https://www.reddit.com{post.get('permalink', '')}",
                        causal_proof=f"reddit-utc:{pid}:{int(cts)}",
                        token_count=estimate_tokens(body),
                        time_precision="second",
                    )
                    yielded += 1
