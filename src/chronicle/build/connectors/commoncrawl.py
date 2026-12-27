"""Common Crawl WET streaming connector (2008-2026): streams plain-text web pages directly per crawl year."""

from __future__ import annotations

import gzip
import hashlib
import zlib
from typing import Iterator

import httpx

from ..schema import ANCHOR_END, Document, Domain, estimate_tokens
from .base import DEFAULT_USER_AGENT, BaseConnector, PoliteHTTPClient

CC_COLLINFO_URL = "https://index.commoncrawl.org/collinfo.json"
CC_DATA_BASE = "https://data.commoncrawl.org/"


class CommonCrawlWETConnector(BaseConnector):
    name = "commoncrawl"
    domain = Domain.WEB
    start_year = 2008
    end_year = ANCHOR_END
    causal_proof_kind = "cc-warc-date-crawl-id"
    throughput_tier = "bulk"
    description = "Common Crawl WET plain-text web snapshots (2008-2026) streamed directly over HTTP"

    def __init__(
        self,
        min_chars: int = 300,
        max_chars: int = 12_000,
        max_wet_files: int = 4,
    ) -> None:
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.max_wet_files = max_wet_files
        self._crawls_by_year: dict[int, list[str]] | None = None

    def _get_crawls_by_year(self, client: PoliteHTTPClient) -> dict[int, list[str]]:
        if self._crawls_by_year is not None:
            return self._crawls_by_year
        resp = client.get(CC_COLLINFO_URL)
        mapping: dict[int, list[str]] = {}
        for item in resp.json():
            cid = item.get("id", "")
            # IDs look like CC-MAIN-2024-10 or CC-MAIN-2013-20
            parts = cid.split("-")
            if len(parts) >= 3 and parts[2].isdigit():
                y = int(parts[2])
                mapping.setdefault(y, []).append(cid)
        self._crawls_by_year = mapping
        return mapping

    def _iter_wet_records(self, wet_url: str, crawl_id: str, year: int, limit: int) -> Iterator[Document]:
        """Stream and incrementally decompress a multi-member gzipped WET file, stopping at `limit` docs."""
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
        buf = b""
        yielded = 0

        with httpx.Client(timeout=45.0, follow_redirects=True, headers={"User-Agent": DEFAULT_USER_AGENT}) as client:
            with client.stream("GET", wet_url) as resp:
                resp.raise_for_status()
                for chunk in resp.iter_bytes(chunk_size=65536):
                    pending = chunk
                    while pending:
                        buf += decompressor.decompress(pending)
                        if decompressor.eof:
                            pending = decompressor.unused_data
                            decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
                        else:
                            pending = b""

                    while b"\r\nWARC/1.0\r\n" in buf:
                        part, buf = buf.split(b"\r\nWARC/1.0\r\n", 1)
                        doc = self._parse_wet_record(part, crawl_id, year)
                        if doc is not None:
                            yield doc
                            yielded += 1
                            if yielded >= limit:
                                return

    def _parse_wet_record(self, raw_record: bytes, crawl_id: str, year: int) -> Document | None:
        sep = b"\r\n\r\n"
        if sep not in raw_record:
            return None
        header_bytes, body_bytes = raw_record.split(sep, 1)
        headers: dict[str, str] = {}
        for line in header_bytes.decode("utf-8", errors="ignore").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        if headers.get("warc-type") != "conversion":
            return None
        warc_date = headers.get("warc-date", "")
        target_uri = headers.get("warc-target-uri", "")
        if len(warc_date) < 4 or int(warc_date[:4]) != year or not target_uri:
            return None

        text = body_bytes.decode("utf-8", errors="ignore").strip()[: self.max_chars]
        if len(text) < self.min_chars:
            return None

        # Quick ASCII ratio heuristic to keep predominantly readable text in the default stream
        ascii_ratio = sum(1 for c in text[:500] if ord(c) < 128) / max(1, len(text[:500]))
        if ascii_ratio < 0.75:
            return None

        rec_id = hashlib.sha1(f"{crawl_id}:{target_uri}:{warc_date}".encode()).hexdigest()[:16]
        title = text.splitlines()[0][:140]
        return Document(
            doc_id=f"cc:{crawl_id}:{rec_id}",
            year=year,
            timestamp=warc_date,
            source="commoncrawl",
            domain=self.domain,
            title=title,
            text=text,
            url=target_uri,
            causal_proof=f"cc-wet:{crawl_id}:{warc_date}",
            token_count=estimate_tokens(text),
        )

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        with PoliteHTTPClient(min_interval_sec=0.3) as client:
            crawls = self._get_crawls_by_year(client).get(year, [])
            if not crawls:
                return
            wet_targets: list[tuple[str, str]] = []
            for crawl_id in crawls[:2]:
                paths_url = f"{CC_DATA_BASE}crawl-data/{crawl_id}/wet.paths.gz"
                try:
                    paths_bytes = gzip.decompress(client.get(paths_url).content)
                    wet_paths = [p.strip() for p in paths_bytes.decode("utf-8").splitlines() if p.strip()]
                except Exception:
                    continue
                if not wet_paths:
                    continue
                # Sample evenly across shards in the crawl for diversity
                step = max(1, len(wet_paths) // max(1, self.max_wet_files))
                for rel_path in wet_paths[::step][: self.max_wet_files]:
                    wet_targets.append((crawl_id, f"{CC_DATA_BASE}{rel_path}"))
                if len(wet_targets) >= self.max_wet_files:
                    break

        yielded = 0
        for crawl_id, wet_url in wet_targets:
            if yielded >= limit:
                break
            remaining = limit - yielded
            try:
                for doc in self._iter_wet_records(wet_url, crawl_id, year, remaining):
                    yield doc
                    yielded += 1
                    if yielded >= limit:
                        return
            except Exception:
                continue
