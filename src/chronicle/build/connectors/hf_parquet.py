"""High-throughput Hugging Face Hub remote Parquet streamer using HTTP Range requests.

Reads ONLY the Parquet footer + required row groups directly over HTTP Range requests
without downloading multi-gigabyte shards — enabling 10B-50B token harvesting from
FineWeb-Edu (2013-2026), Common Corpus (1980-2026), and any custom HF Parquet dataset.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
from typing import Iterator

import httpx
import pyarrow.parquet as pq

from ..hygiene import extract_clean_title
from ..schema import ANCHOR_END, BASE_ERA_START, Document, Domain, estimate_tokens
from .base import DEFAULT_USER_AGENT, BaseConnector, PoliteHTTPClient

HF_API_BASE = "https://huggingface.co/api/datasets"
HF_RESOLVE_BASE = "https://huggingface.co/datasets"


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file-like object backed by HTTP Range requests for PyArrow ParquetFile."""

    def __init__(self, url: str, headers: dict[str, str] | None = None, timeout: float = 45.0) -> None:
        self.url = url
        self._headers = {"User-Agent": DEFAULT_USER_AGENT, **(headers or {})}
        self._client = httpx.Client(timeout=timeout, follow_redirects=True, headers=self._headers)
        head = self._client.head(url)
        head.raise_for_status()
        # Follow resolved URL (e.g. Hugging Face LFS / Xet CDN) for faster subsequent Range requests
        self._resolved_url = str(head.url)
        cl = head.headers.get("content-length")
        if not cl:
            # Fallback: probe last byte via Range header
            probe = self._client.get(self._resolved_url, headers={"Range": "bytes=0-0"})
            probe.raise_for_status()
            cr = probe.headers.get("content-range", "")
            cl = cr.rsplit("/", 1)[-1] if "/" in cr else "0"
        self._size = int(cl)
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = max(0, min(self._size, offset))
        elif whence == io.SEEK_CUR:
            self._pos = max(0, min(self._size, self._pos + offset))
        elif whence == io.SEEK_END:
            self._pos = max(0, min(self._size, self._size + offset))
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        if size is None or size < 0:
            end = self._size - 1
        else:
            end = min(self._size - 1, self._pos + size - 1)
        if end < self._pos:
            return b""
        resp = self._client.get(self._resolved_url, headers={"Range": f"bytes={self._pos}-{end}"})
        resp.raise_for_status()
        data = resp.content
        self._pos += len(data)
        return data

    def readinto(self, b: bytearray | memoryview) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def close(self) -> None:
        if not self.closed:
            self._client.close()
            super().close()


def _hf_auth_headers() -> dict[str, str]:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


class HFFineWebEduConnector(BaseConnector):
    """Streams HuggingFaceFW/fineweb-edu Parquet shards natively partitioned by CC-MAIN-YYYY-WW (2013-2026)."""

    name = "hf_fineweb_edu"
    domain = Domain.WEB
    start_year = 2013
    end_year = ANCHOR_END
    causal_proof_kind = "fineweb-cc-dump-date"
    throughput_tier = "bulk"
    description = "HuggingFace FineWeb-Edu (15T pool) streamed by CC-MAIN-YYYY-WW via HTTP Range Parquet"

    def __init__(self, repo_id: str = "HuggingFaceFW/fineweb-edu", max_shards_per_year: int = 3) -> None:
        self.repo_id = repo_id
        self.max_shards_per_year = max_shards_per_year
        self._dirs_by_year: dict[int, list[str]] | None = None

    def _get_dirs_by_year(self, client: PoliteHTTPClient) -> dict[int, list[str]]:
        if self._dirs_by_year is not None:
            return self._dirs_by_year
        resp = client.get(f"{HF_API_BASE}/{self.repo_id}/tree/main/data", headers=_hf_auth_headers())
        mapping: dict[int, list[str]] = {}
        for item in resp.json():
            path = item.get("path", "")
            m = re.search(r"CC-MAIN-(\d{4})-\d+", path)
            if m:
                y = int(m.group(1))
                mapping.setdefault(y, []).append(path)
        self._dirs_by_year = mapping
        return mapping

    def fetch_year(self, year: int, limit: int = 100) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        headers = _hf_auth_headers()
        with PoliteHTTPClient(min_interval_sec=0.15) as client:
            dirs = self._get_dirs_by_year(client).get(year, [])
            if not dirs:
                return
            parquet_urls: list[tuple[str, str]] = []
            for dpath in dirs[:2]:
                try:
                    files = client.get(f"{HF_API_BASE}/{self.repo_id}/tree/main/{dpath}", headers=headers).json()
                except Exception:
                    continue
                for f in files:
                    fpath = f.get("path", "")
                    if fpath.endswith(".parquet"):
                        dump_name = dpath.rsplit("/", 1)[-1]
                        parquet_urls.append((dump_name, f"{HF_RESOLVE_BASE}/{self.repo_id}/resolve/main/{fpath}"))
                        if len(parquet_urls) >= self.max_shards_per_year:
                            break
                if len(parquet_urls) >= self.max_shards_per_year:
                    break

        yielded = 0
        for dump_name, url in parquet_urls:
            if yielded >= limit:
                break
            try:
                with HTTPRangeFile(url, headers=headers) as rf:
                    pf = pq.ParquetFile(rf)
                    available = set(pf.schema.names)
                    cols = [c for c in ("id", "text", "url", "date", "dump", "score") if c in available]
                    for rg_idx in range(pf.num_row_groups):
                        if yielded >= limit:
                            break
                        table = pf.read_row_group(rg_idx, columns=cols)
                        for row in table.to_pylist():
                            if yielded >= limit:
                                break
                            text = (row.get("text") or "").strip()
                            if len(text) < 150:
                                continue
                            date_str = str(row.get("date") or f"{year:04d}-06-15T00:00:00Z")
                            if len(date_str) >= 4 and date_str[:4].isdigit() and int(date_str[:4]) != year:
                                continue
                            raw_id = str(row.get("id") or hashlib.sha1(text[:200].encode()).hexdigest()[:16])
                            doc_url = str(row.get("url") or "")
                            title = extract_clean_title(text, fallback=doc_url)
                            yield Document(
                                doc_id=f"{self.name}:{dump_name}:{raw_id}",
                                year=year,
                                timestamp=date_str if "T" in date_str else f"{year:04d}-06-15T00:00:00Z",
                                source=self.name.replace("_", "-"),
                                domain=self.domain,
                                title=title,
                                text=text,
                                url=doc_url,
                                causal_proof=f"fineweb-dump:{dump_name}:{date_str}",
                                token_count=estimate_tokens(text),
                                time_precision="second",
                            )
                            yielded += 1
            except Exception:
                continue


class HFCommonCorpusConnector(BaseConnector):
    """Streams PleIAs/common_corpus (2T+ open historical texts) filtered by publication year (1980-2026)."""

    name = "hf_common_corpus"
    domain = Domain.WEB
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "common-corpus-pub-year"
    throughput_tier = "bulk"
    native_precision = "year"
    description = "PleIAs Common Corpus (2T+ public-domain books/news/gov/law) streamed via HTTP Range Parquet"

    def __init__(
        self,
        repo_id: str = "PleIAs/common_corpus",
        max_shards_to_scan: int = 3,
        max_row_groups_per_shard: int = 2,
    ) -> None:
        self.repo_id = repo_id
        self.max_shards_to_scan = max_shards_to_scan
        self.max_row_groups_per_shard = max_row_groups_per_shard
        self._parquet_urls: list[str] | None = None

    def _discover_parquet_urls(self) -> list[str]:
        if self._parquet_urls is not None:
            return self._parquet_urls
        headers = _hf_auth_headers()
        urls: list[str] = []
        with PoliteHTTPClient(min_interval_sec=0.15) as client:
            tree = client.get(f"{HF_API_BASE}/{self.repo_id}/tree/main", headers=headers).json()
            for item in tree:
                path = item.get("path", "")
                if item.get("type") == "file" and path.endswith(".parquet"):
                    urls.append(f"{HF_RESOLVE_BASE}/{self.repo_id}/resolve/main/{path}")
                elif item.get("type") == "directory" and len(urls) < self.max_shards_to_scan * 4:
                    try:
                        sub = client.get(f"{HF_API_BASE}/{self.repo_id}/tree/main/{path}", headers=headers).json()
                        for f in sub:
                            fp = f.get("path", "")
                            if fp.endswith(".parquet"):
                                urls.append(f"{HF_RESOLVE_BASE}/{self.repo_id}/resolve/main/{fp}")
                                if len(urls) >= self.max_shards_to_scan * 4:
                                    break
                    except Exception:
                        continue
        self._parquet_urls = urls
        return urls

    def fetch_year(self, year: int, limit: int = 50) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        headers = _hf_auth_headers()
        urls = self._discover_parquet_urls()[: self.max_shards_to_scan]
        yielded = 0

        for url in urls:
            if yielded >= limit:
                break
            try:
                with HTTPRangeFile(url, headers=headers) as rf:
                    pf = pq.ParquetFile(rf)
                    names = set(pf.schema.names)
                    text_col = next((c for c in ("text", "complete_text", "content") if c in names), None)
                    date_col = next((c for c in ("date", "year", "publication_year") if c in names), None)
                    if not text_col or not date_col:
                        continue
                    cols = [c for c in (text_col, date_col, "identifier", "collection", "language", "title") if c in names]
                    for rg_idx in range(min(pf.num_row_groups, self.max_row_groups_per_shard)):
                        if yielded >= limit:
                            break
                        table = pf.read_row_group(rg_idx, columns=cols)
                        for row in table.to_pylist():
                            if yielded >= limit:
                                break
                            raw_date = str(row.get(date_col) or "")
                            m = re.search(r"\b(19[89]\d|20[0-2]\d)\b", raw_date)
                            if not m or int(m.group(1)) != year:
                                continue
                            lang = str(row.get("language") or "en").lower()
                            if lang not in ("en", "eng", "english", ""):
                                continue
                            text = (row.get(text_col) or "").strip()[:30_000]
                            if len(text) < 120:
                                continue
                            ident = str(row.get("identifier") or hashlib.sha1(text[:200].encode()).hexdigest()[:16])
                            coll = str(row.get("collection") or "common_corpus")
                            title = str(row.get("title") or text.splitlines()[0][:140])
                            yield Document(
                                doc_id=f"common_corpus:{ident}:{year}",
                                year=year,
                                timestamp=f"{year:04d}-06-15T00:00:00Z",
                                source=f"common-corpus:{coll}",
                                domain=self.domain,
                                title=title,
                                text=text,
                                url="",
                                causal_proof=f"common-corpus:{coll}:{raw_date}",
                                token_count=estimate_tokens(text),
                            )
                            yielded += 1
            except Exception:
                continue
