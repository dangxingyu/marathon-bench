"""Common Crawl News (CC-NEWS) streaming WARC connector (2016-2026): global news directly from S3/HTTP."""

from __future__ import annotations

import gzip
import hashlib
import zlib
from typing import Iterator

import httpx

from ..schema import ANCHOR_END, Document, Domain, estimate_tokens
from .base import DEFAULT_USER_AGENT, BaseConnector, PoliteHTTPClient, html_to_text

CC_DATA_BASE = "https://data.commoncrawl.org/"


class CommonCrawlNewsConnector(BaseConnector):
    """Streams global news articles directly from Common Crawl's CC-NEWS monthly WARC archives (2016-2026)."""

    name = "cc_news"
    domain = Domain.NEWS
    start_year = 2016
    end_year = ANCHOR_END
    causal_proof_kind = "cc-news-warc-date"
    throughput_tier = "bulk"
    native_precision = "second"
    description = "Common Crawl CC-NEWS global news WARC archives (2016-2026) streamed over HTTP"

    def __init__(
        self,
        min_chars: int = 350,
        max_chars: int = 12_000,
        months_to_sample: tuple[int, ...] | None = None,
        max_warc_per_month: int = 1,
    ) -> None:
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.months_to_sample = tuple(range(1, 13)) if months_to_sample is None else months_to_sample
        self.max_warc_per_month = max(1, int(max_warc_per_month))

    def _iter_warc_html(self, warc_url: str, year: int, limit: int) -> Iterator[Document]:
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
        buf = b""
        yielded = 0

        with httpx.Client(timeout=45.0, follow_redirects=True, headers={"User-Agent": DEFAULT_USER_AGENT}) as client:
            with client.stream("GET", warc_url) as resp:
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
                        doc = self._parse_response_record(part, year)
                        if doc is not None:
                            yield doc
                            yielded += 1
                            if yielded >= limit:
                                return

                tail = decompressor.flush()
                if tail:
                    buf += tail
                if buf.strip() and yielded < limit:
                    doc = self._parse_response_record(buf, year)
                    if doc is not None:
                        yield doc

    def _parse_response_record(self, raw_record: bytes, year: int) -> Document | None:
        if b"\r\n\r\n" not in raw_record:
            return None
        warc_hdr_bytes, rest = raw_record.split(b"\r\n\r\n", 1)
        headers: dict[str, str] = {}
        for line in warc_hdr_bytes.decode("utf-8", errors="ignore").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        if headers.get("warc-type") != "response":
            return None
        warc_date = headers.get("warc-date", "")
        target_uri = headers.get("warc-target-uri", "")
        if len(warc_date) < 4 or not warc_date[:4].isdigit() or int(warc_date[:4]) != year or not target_uri:
            return None

        # Strip HTTP response headers to reach HTML payload
        if b"\r\n\r\n" not in rest:
            return None
        http_hdr_bytes, html_bytes = rest.split(b"\r\n\r\n", 1)
        http_hdr = http_hdr_bytes.decode("latin-1", errors="ignore").lower()
        http_lines = http_hdr.splitlines()
        if not http_lines or " 200" not in http_lines[0] or "text/html" not in http_hdr:
            return None

        html_str = html_bytes[:120_000].decode("utf-8", errors="ignore")
        text = html_to_text(html_str)[: self.max_chars]
        if len(text) < self.min_chars:
            return None

        ascii_ratio = sum(1 for c in text[:500] if ord(c) < 128) / max(1, len(text[:500]))
        if ascii_ratio < 0.80:
            return None

        rec_id = hashlib.sha1(f"{target_uri}:{warc_date}".encode()).hexdigest()[:16]
        title = text.splitlines()[0][:140]
        return Document(
            doc_id=f"cc_news:{year}:{rec_id}",
            year=year,
            timestamp=warc_date,
            source="cc-news",
            domain=self.domain,
            title=title,
            text=text,
            url=target_uri,
            causal_proof=f"cc-news-warc:{warc_date}",
            token_count=estimate_tokens(text),
            time_precision="second",
        )

    def fetch_year(self, year: int, limit: int = 20) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        warc_urls: list[str] = []
        with PoliteHTTPClient(min_interval_sec=0.25) as client:
            for month in self.months_to_sample:
                paths_url = f"{CC_DATA_BASE}crawl-data/CC-NEWS/{year:04d}/{month:02d}/warc.paths.gz"
                try:
                    raw = gzip.decompress(client.get(paths_url).content)
                    paths = [p.strip() for p in raw.decode("utf-8").splitlines() if p.strip()]
                    if paths:
                        k = min(self.max_warc_per_month, len(paths))
                        if k == 1:
                            chosen = [paths[0]]
                        else:
                            indices = sorted({(i * (len(paths) - 1)) // (k - 1) for i in range(k)})
                            chosen = [paths[idx] for idx in indices]
                        warc_urls.extend(f"{CC_DATA_BASE}{p}" for p in chosen)
                except Exception:
                    continue

        if not warc_urls:
            return
        yielded = 0
        per_file = max(1, (limit + len(warc_urls) - 1) // len(warc_urls))
        for warc_url in warc_urls:
            if yielded >= limit:
                break
            try:
                for doc in self._iter_warc_html(warc_url, year, min(per_file, limit - yielded)):
                    yield doc
                    yielded += 1
                    if yielded >= limit:
                        return
            except Exception:
                continue
