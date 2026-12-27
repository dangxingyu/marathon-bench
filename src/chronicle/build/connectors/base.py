"""Base connector abstraction, polite HTTP client, HTML cleaner, zstd year-partitioned staging & checkpoints."""

from __future__ import annotations

import io
import json
import re
import threading
import time
from abc import ABC, abstractmethod
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable, Iterator

import httpx
import zstandard as zstd

from ..schema import ANCHOR_END, BASE_ERA_START, Document, Domain, estimate_tokens
from ..temporal import TimePrecision, compute_available_after_epoch

DEFAULT_USER_AGENT = "Chronicle/1.0 (+https://github.com/dangxingyu/marathon-bench)"


# ---------------------------------------------------------------------------
# Fast zero-dependency HTML -> clean prose extractor
# ---------------------------------------------------------------------------

_WAYBACK_TOOLBAR_RE = re.compile(
    r"<!--\s*BEGIN WAYBACK TOOLBAR INSERT\s*-->.*?<!--\s*END WAYBACK TOOLBAR INSERT\s*-->",
    re.IGNORECASE | re.DOTALL,
)


class _HTMLTextExtractor(HTMLParser):
    """Strips script/style/nav/footer/svg tags, preserves paragraph breaks, and recovers from unclosed 1990s tags."""

    SKIP_TAGS = {"script", "style", "noscript", "svg", "iframe", "head", "nav", "footer", "aside", "form", "select", "button", "template"}
    PARAGRAPH_TAGS = {"p", "article", "section", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "li", "div"}
    LINE_TAGS = {"br", "tr"}
    CELL_TAGS = {"td", "th"}
    RECOVERY_TAGS = {"body", "main", "article"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self.RECOVERY_TAGS:
            self._skip_depth = 0
        if t in self.SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0:
            if t in self.PARAGRAPH_TAGS:
                self._chunks.append("\n\n")
            elif t in self.LINE_TAGS:
                self._chunks.append("\n")
            elif t in self.CELL_TAGS:
                self._chunks.append(" ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0:
            if t in self.PARAGRAPH_TAGS:
                self._chunks.append("\n\n")
            elif t in self.LINE_TAGS:
                self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._chunks.append(data)

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        paras: list[str] = []
        for block in re.split(r"\n{2,}", raw):
            lines = [" ".join(ln.split()) for ln in block.splitlines()]
            cleaned = "\n".join(ln for ln in lines if ln)
            if cleaned:
                paras.append(cleaned)
        return "\n\n".join(paras)


def html_to_text(html: str) -> str:
    """Convert raw HTML into clean normalized plain text with paragraph preservation & Wayback toolbar stripping."""
    html = _WAYBACK_TOOLBAR_RE.sub("", html)
    parser = _HTMLTextExtractor()
    parser.feed(html)
    parser.close()
    return re.sub(r"\n{3,}", "\n\n", parser.get_text()).strip()


# ---------------------------------------------------------------------------
# Polite rate-limited HTTP client with retry/backoff & connection pooling
# ---------------------------------------------------------------------------

class PoliteHTTPClient:
    """Thread-safe wrapper around httpx.Client with per-request pacing and exponential backoff."""

    def __init__(
        self,
        min_interval_sec: float = 0.2,
        timeout: float = 30.0,
        max_retries: int = 3,
        user_agent: str = DEFAULT_USER_AGENT,
    ) -> None:
        self.min_interval_sec = min_interval_sec
        self.max_retries = max_retries
        self._last_request_at = 0.0
        self._throttle_lock = threading.Lock()
        self._client = httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            headers={"User-Agent": user_agent},
        )

    def _throttle(self) -> None:
        if self.min_interval_sec <= 0:
            return
        with self._throttle_lock:
            elapsed = time.monotonic() - self._last_request_at
            if elapsed < self.min_interval_sec:
                time.sleep(self.min_interval_sec - elapsed)
            self._last_request_at = time.monotonic()

    def get(self, url: str, params: dict | None = None, headers: dict | None = None) -> httpx.Response:
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            self._throttle()
            try:
                resp = self._client.get(url, params=params, headers=headers)
                if resp.status_code in (429, 500, 502, 503, 504):
                    retry_after = resp.headers.get("Retry-After")
                    wait = float(retry_after) if (retry_after and retry_after.isdigit()) else (2**attempt) * max(1.0, self.min_interval_sec)
                    time.sleep(min(wait, 20.0))
                    last_err = httpx.HTTPStatusError(
                        f"HTTP {resp.status_code}", request=resp.request, response=resp
                    )
                    continue
                resp.raise_for_status()
                return resp
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last_err = e
                time.sleep(min((2**attempt) * 1.0, 15.0))
        assert last_err is not None
        raise last_err

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "PoliteHTTPClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Thread-safe Resumable Checkpoint Store
# ---------------------------------------------------------------------------

class CheckpointStore:
    """Thread-safe tracker of completed (connector_name, year) slices for resumable harvests."""

    _lock = threading.Lock()

    def __init__(self, path: Path) -> None:
        self.path = path
        self._data: dict[str, dict[str, dict[str, int]]] = {}
        with self._lock:
            if path.exists():
                raw = json.loads(path.read_text(encoding="utf-8"))
                # Normalize legacy int counts -> {"docs": n, "tokens": 0}
                for conn, years in raw.items():
                    self._data[conn] = {}
                    for y, val in years.items():
                        if isinstance(val, int):
                            self._data[conn][y] = {"docs": val, "tokens": 0}
                        else:
                            self._data[conn][y] = val

    def is_done(self, connector: str, year: int) -> bool:
        with self._lock:
            return str(year) in self._data.get(connector, {})

    def mark_done(self, connector: str, year: int, count: int, tokens: int = 0) -> None:
        with self._lock:
            if self.path.exists():
                disk = json.loads(self.path.read_text(encoding="utf-8"))
                for k, v in disk.items():
                    self._data.setdefault(k, {})
                    for y, val in v.items():
                        self._data[k][y] = {"docs": val, "tokens": 0} if isinstance(val, int) else val
            self._data.setdefault(connector, {})[str(year)] = {"docs": count, "tokens": tokens}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._data, indent=2, sort_keys=True), encoding="utf-8")
            tmp.replace(self.path)


# ---------------------------------------------------------------------------
# Year-partitioned Zstd JSONL & legacy flat JSONL staging I/O
# ---------------------------------------------------------------------------

def write_raw_jsonl(docs: Iterable[Document], out_path: Path, compress: bool | None = None) -> int:
    """Write validated documents to `.jsonl` or `.jsonl.zst` (auto-detected by suffix)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    use_zst = out_path.suffix == ".zst" if compress is None else compress
    count = 0

    if use_zst:
        cctx = zstd.ZstdCompressor(level=3)
        with out_path.open("ab") as fh:
            with cctx.stream_writer(fh, closefd=False) as writer:
                for doc in docs:
                    if doc.token_count == 0:
                        doc.token_count = estimate_tokens(doc.text)
                    writer.write((doc.model_dump_json() + "\n").encode("utf-8"))
                    count += 1
    else:
        with out_path.open("a", encoding="utf-8") as f:
            for doc in docs:
                if doc.token_count == 0:
                    doc.token_count = estimate_tokens(doc.text)
                f.write(doc.model_dump_json() + "\n")
                count += 1
    return count


def _iter_jsonl_file(path: Path) -> Iterator[Document]:
    if path.suffix == ".zst":
        dctx = zstd.ZstdDecompressor()
        with path.open("rb") as fh:
            with dctx.stream_reader(fh) as reader:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
                for line in text_stream:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield Document.model_validate_json(line)
                    except Exception:
                        continue
    else:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield Document.model_validate_json(line)
                except Exception:
                    continue


def read_raw_jsonl(raw_dir: Path) -> Iterator[Document]:
    """Stream all staged raw files (flat `.jsonl`/`.jsonl.zst` and `year=YYYY/*.jsonl*`)."""
    if not raw_dir.exists():
        return
    files = sorted(
        list(raw_dir.glob("*.jsonl"))
        + list(raw_dir.glob("*.jsonl.zst"))
        + list(raw_dir.glob("year=*/*.jsonl"))
        + list(raw_dir.glob("year=*/*.jsonl.zst"))
    )
    for path in files:
        yield from _iter_jsonl_file(path)


def iter_raw_for_year(raw_dir: Path, year: int) -> Iterator[Document]:
    """Stream ONLY documents for `year` — O(single year) RAM when staged under `raw/year=YYYY/`."""
    if not raw_dir.exists():
        return
    year_dir = raw_dir / f"year={year}"
    if year_dir.exists():
        for path in sorted(list(year_dir.glob("*.jsonl")) + list(year_dir.glob("*.jsonl.zst"))):
            for doc in _iter_jsonl_file(path):
                if doc.year == year:
                    yield doc

    # Also support legacy flat files in `raw/*.jsonl*`
    for path in sorted(list(raw_dir.glob("*.jsonl")) + list(raw_dir.glob("*.jsonl.zst"))):
        for doc in _iter_jsonl_file(path):
            if doc.year == year:
                yield doc


# ---------------------------------------------------------------------------
# BaseConnector ABC
# ---------------------------------------------------------------------------

class BaseConnector(ABC):
    """Abstract base class for all causally timestamped Chronicle connectors."""

    name: str
    domain: Domain
    start_year: int = BASE_ERA_START
    end_year: int = ANCHOR_END
    causal_proof_kind: str = "archive-timestamp"
    throughput_tier: str = "api"  # "bulk" | "stream" | "api"
    native_precision: TimePrecision = "second"
    requires_api_key: str | None = None
    description: str = ""

    def supports_year(self, year: int) -> bool:
        return self.start_year <= year <= self.end_year

    @abstractmethod
    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        """Yield up to `limit` causally verified documents strictly from `year`."""

    def harvest(
        self,
        out_dir: Path,
        start_year: int = BASE_ERA_START,
        end_year: int = ANCHOR_END,
        per_year: int = 10,
        max_tokens_per_year: int | None = None,
        resume: bool = True,
        compress: bool = True,
    ) -> tuple[int, int]:
        """Harvest years into `out_dir/raw/year=YYYY/{name}.jsonl.zst` with token-cap & checkpointing.

        Returns `(total_docs_written, total_tokens_written)`.
        """
        ckpt = CheckpointStore(out_dir / "state" / "checkpoints.json")
        total_docs = 0
        total_tokens = 0
        ext = "jsonl.zst" if compress else "jsonl"

        lo = max(self.start_year, start_year)
        hi = min(self.end_year, end_year)
        for year in range(lo, hi + 1):
            if resume and ckpt.is_done(self.name, year):
                continue
            valid_docs: list[Document] = []
            year_tokens = 0
            for doc in self.fetch_year(year, limit=per_year):
                if doc.year != year:
                    continue
                if doc.token_count == 0:
                    doc.token_count = estimate_tokens(doc.text)
                if doc.time_precision == "second" and self.native_precision != "second":
                    doc.time_precision = self.native_precision
                    doc.available_after_epoch = compute_available_after_epoch(
                        doc.timestamp, doc.year, doc.time_precision
                    )
                valid_docs.append(doc)
                year_tokens += doc.token_count
                if max_tokens_per_year is not None and year_tokens >= max_tokens_per_year:
                    break

            raw_path = out_dir / "raw" / f"year={year}" / f"{self.name}.{ext}"
            written = write_raw_jsonl(valid_docs, raw_path, compress=compress) if valid_docs else 0
            ckpt.mark_done(self.name, year, written, tokens=year_tokens)
            total_docs += written
            total_tokens += year_tokens
        return total_docs, total_tokens
