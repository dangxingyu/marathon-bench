"""Bring-Your-Own Bulk Dump connector: ingests local Parquet or JSONL(.zst) historical dumps."""

from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq
import zstandard as zstd

from ..schema import ANCHOR_END, BASE_ERA_START, Document, Domain, estimate_tokens
from .base import BaseConnector


class LocalBulkConnector(BaseConnector):
    """Ingest any local Parquet / JSONL / JSONL.zst dump into the causal Chronicle pipeline."""

    name = "local_bulk"
    domain = Domain.WEB
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "local-dump-timestamp"
    throughput_tier = "bulk"
    description = "Bring-your-own local Parquet / JSONL(.zst) historical dump importer"

    def __init__(
        self,
        input_path: Path | None = None,
        text_col: str = "text",
        date_col: str = "date",
        title_col: str = "title",
        url_col: str = "url",
        domain: Domain = Domain.WEB,
        source_name: str = "local-bulk",
    ) -> None:
        self.input_path = input_path
        self.text_col = text_col
        self.date_col = date_col
        self.title_col = title_col
        self.url_col = url_col
        self.domain = domain
        self.source_name = source_name

    def _iter_rows(self, path: Path) -> Iterator[dict]:
        if path.suffix == ".parquet":
            pf = pq.ParquetFile(path)
            for rg in range(pf.num_row_groups):
                yield from pf.read_row_group(rg).to_pylist()
        elif path.suffix == ".zst":
            dctx = zstd.ZstdDecompressor()
            with path.open("rb") as fh:
                with dctx.stream_reader(fh) as reader:
                    for line in io.TextIOWrapper(reader, encoding="utf-8"):
                        if line.strip():
                            yield json.loads(line)
        else:
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        yield json.loads(line)

    def fetch_year(self, year: int, limit: int = 1000) -> Iterator[Document]:
        if self.input_path is None or not self.input_path.exists():
            return
        files = [self.input_path] if self.input_path.is_file() else sorted(
            list(self.input_path.glob("**/*.parquet"))
            + list(self.input_path.glob("**/*.jsonl"))
            + list(self.input_path.glob("**/*.jsonl.zst"))
        )
        yielded = 0
        for fpath in files:
            if yielded >= limit:
                break
            for row in self._iter_rows(fpath):
                if yielded >= limit:
                    break
                raw_date = str(row.get(self.date_col) or row.get("year") or "")
                m = re.search(r"\b(19[89]\d|20[0-2]\d)\b", raw_date)
                if not m or int(m.group(1)) != year:
                    continue
                text = str(row.get(self.text_col) or "").strip()
                if len(text) < 40:
                    continue
                ts, prec = local_timestamp(raw_date, year)
                title = str(row.get(self.title_col) or text.splitlines()[0][:140])
                url = str(row.get(self.url_col) or "")
                doc_hash = hashlib.sha1(f"{fpath.name}:{text[:200]}".encode()).hexdigest()[:16]
                yield Document(
                    doc_id=f"{self.source_name}:{year}:{doc_hash}",
                    year=year,
                    timestamp=ts,
                    time_precision=prec,
                    source=self.source_name,
                    domain=self.domain,
                    title=title,
                    text=text,
                    url=url,
                    causal_proof=f"local-dump:{fpath.name}:{raw_date}",
                    token_count=estimate_tokens(text),
                )
                yielded += 1


_FULL_TS = re.compile(r"^(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2})(?:\.\d+)?(Z|[+-]00:?00)?$")
_DAY = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_MONTH = re.compile(r"^(\d{4})-(\d{2})$")


def local_timestamp(raw_date: str, year: int) -> tuple[str, str]:
    """Map a dump's date field to (timestamp, precision) without inventing precision.

    Before the 2026-12-21 audit every value without a "T" became June 15 at SECOND precision, so a row dated
    2024-12-31 (or only "2024") unlocked on 2024-06-15. Now a day stays a day (unlocks at its 23:59:59Z), a month a
    month, and anything else the whole year. Full timestamps are accepted only in UTC.
    """
    raw = raw_date.strip()
    m = _FULL_TS.match(raw)
    if m and (m.group(3) is not None):
        return f"{m.group(1)}T{m.group(2)}Z", "second"
    m = _DAY.match(raw[:10]) if len(raw) >= 10 else None
    if m and int(m.group(1)) == year:
        return f"{raw[:10]}T00:00:00Z", "day"
    m = _MONTH.match(raw[:7]) if len(raw) >= 7 else None
    if m and int(m.group(1)) == year:
        return f"{raw[:7]}-01T00:00:00Z", "month"
    return f"{year:04d}-01-01T00:00:00Z", "year"
