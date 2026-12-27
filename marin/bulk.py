"""Pinned public Parquet sources for a compact chronological rebuild on Iris."""

import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pyarrow.parquet as pq
import xxhash

from chronicle.build.connectors.base import html_to_text, write_raw_jsonl
from chronicle.build.schema import Document, Domain, estimate_tokens
from store import read, upload, write

PATENTS = "common-pile/uspto/resolve/e8b975381547f026e2ccfe721f785dcb6a2fa9a0"
HN = "open-index/hacker-news/resolve/c54ced5973b95d80cd934b8921f44ec8d87c3cd1"


def fetch(part, path):
    with httpx.stream(
        "GET", "https://huggingface.co/datasets/" + part, follow_redirects=True, timeout=180
    ) as resp:
        resp.raise_for_status()
        with path.open("wb") as f:
            for chunk in resp.iter_bytes(1 << 20):
                f.write(chunk)
    print(part, path.stat().st_size, flush=True)


def save(prefix, year, source, docs, part):
    key = f"{prefix}/{source}/{year}"
    if not docs:
        raise ValueError(f"empty {key}")
    if read(key + ".json"):
        return
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "data.jsonl.zst"
        n = write_raw_jsonl(docs, path)
        item = dict(
            year=year,
            source=source,
            docs=n,
            tokens=sum(d.token_count for d in docs),
            part=part,
            **upload(path, key + ".jsonl.zst"),
        )
        write(key + ".json", item)
        print(key, n, item["tokens"], flush=True)


def patents(prefix):
    # "created" is often the filing date. Gate at publication, never filing.
    part = PATENTS + "/uspto_0.parquet"
    docs = defaultdict(list)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "uspto.parquet"
        fetch(part, path)
        for batch in pq.ParquetFile(path).iter_batches(512, columns=["id", "metadata", "text"]):
            for row in batch.to_pylist():
                day = row["metadata"]["publication_date"]
                if not day:
                    continue
                year = date.fromisoformat(day).year
                if not 1980 <= year <= 2023 or len(docs[year]) >= 450:
                    continue
                ident = row["id"]
                text = (row["text"] or "").strip()[:10000]
                if len(text) < 800:
                    continue
                docs[year].append(
                    Document(
                        doc_id=f"uspto:{ident}",
                        year=year,
                        timestamp=day + "T00:00:00Z",
                        time_precision="day",
                        source="uspto",
                        domain=Domain.LAW,
                        title=ident,
                        text=text,
                        token_count=estimate_tokens(text),
                        url="https://patents.google.com/patent/" + ident.replace("-", ""),
                        causal_proof=f"uspto-publication:{ident}:{day}",
                    )
                )
    for year in sorted(docs):
        save(prefix, year, "uspto", docs[year], part)


def comments(prefix, year, month):
    # Sample by stable ID within each UTC day, without ranking by eventual votes.
    source = f"hn{month:02}"
    if read(f"{prefix}/{source}/{year}.json"):
        return
    part = f"{HN}/data/{year}/{year}-{month:02}.parquet"
    by_day = defaultdict(list)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "month.parquet"
        fetch(part, path)
        cols = ["id", "time", "text", "deleted", "dead", "parent"]
        for batch in pq.ParquetFile(path).iter_batches(8192, columns=cols):
            for row in batch.to_pylist():
                if row["dead"] or row["deleted"] or not row["parent"] or len(row["text"]) < 850:
                    continue
                ts = row["time"].astimezone(timezone.utc)
                if (ts.year, ts.month) != (year, month):
                    continue
                ident = str(row["id"])
                by_day[ts.date()].append(
                    (xxhash.xxh64_intdigest(ident.encode()), ident, ts, row["text"])
                )
    docs = []
    counts = Counter()
    for day, entries in sorted(by_day.items()):
        for _, ident, ts, raw in sorted(entries):
            text = html_to_text(raw)[:5000]
            if len(text) < 800:
                continue
            timestamp = ts.strftime("%Y-%m-%dT%H:%M:%SZ")
            docs.append(
                Document(
                    doc_id=f"hn:{ident}",
                    year=year,
                    timestamp=timestamp,
                    source="hn-comment",
                    domain=Domain.FORUM,
                    title="",
                    text=text,
                    token_count=estimate_tokens(text),
                    url=f"https://news.ycombinator.com/item?id={ident}",
                    causal_proof=f"hn-created:{ident}:{timestamp}",
                )
            )
            counts[day] += 1
            if counts[day] == 160:
                break
    save(prefix, year, source, docs, part)


if __name__ == "__main__":
    kind, prefix, *years = sys.argv[1:]
    if kind == "patents":
        patents(prefix)
    elif kind == "comments":
        with ThreadPoolExecutor(3) as pool:
            tasks = [
                pool.submit(comments, prefix, int(y), m)
                for y in years
                for m in range(1, 2 if int(y) == 2026 else 13)
            ]
            for task in tasks:
                task.result()
    else:
        raise ValueError(kind)
