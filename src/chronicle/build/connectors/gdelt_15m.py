"""GDELT 2.0 15-Minute Global Knowledge Graph (GKG) connector (2015-2026): true 15-minute buckets."""

from __future__ import annotations

import csv
import hashlib
import io
import zipfile
from typing import Iterator

from ..schema import ANCHOR_END, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient

GDELT_V2_BASE = "http://data.gdeltproject.org/gdeltv2/"
GDELT_LASTUPDATE_URL = f"{GDELT_V2_BASE}lastupdate.txt"

# Representative 15-minute timestamps sampled across a year when harvesting by year
_DEFAULT_SAMPLE_SLOTS = (
    "0215120000",  # Feb 15 12:00:00 UTC
    "0515150000",  # May 15 15:00:00 UTC
    "0815180000",  # Aug 15 18:00:00 UTC
    "1115141500",  # Nov 15 14:15:00 UTC
)


def _parse_gkg_zip(raw_zip: bytes, fallback_ts: str, limit: int) -> Iterator[Document]:
    """Parse GDELT 2.0 15-minute `.gkg.csv.zip` into causally stamped news intelligence docs."""
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        csv_name = zf.namelist()[0]
        with zf.open(csv_name) as fh:
            reader = csv.reader(io.TextIOWrapper(fh, encoding="utf-8", errors="ignore"), delimiter="\t")
            yielded = 0
            for row in reader:
                if yielded >= limit:
                    break
                if len(row) < 16:
                    continue
                gkg_id = row[0].strip()
                date14 = row[1].strip() or fallback_ts
                source_common = row[3].strip()
                doc_url = row[4].strip()
                themes = row[7].replace(";", ", ").strip()
                locations = row[9].strip()
                persons = row[11].replace(";", ", ").strip()
                orgs = row[13].replace(";", ", ").strip()
                tone = row[15].split(",")[0].strip() if row[15] else "0"

                if len(date14) < 14 or not date14[:4].isdigit() or not doc_url:
                    continue
                year = int(date14[:4])
                iso_ts = (
                    f"{date14[0:4]}-{date14[4:6]}-{date14[6:8]}"
                    f"T{date14[8:10]}:{date14[10:12]}:{date14[12:14]}Z"
                )
                # Extract clean slug from URL as readable headline fallback
                slug = doc_url.rstrip("/").rsplit("/", 1)[-1].replace("-", " ").replace("_", " ")[:120]
                title = f"[{source_common}] {slug}" if slug else f"GDELT 15m Report ({source_common})"
                loc_names = ", ".join(
                    part.split("#")[1] for part in locations.split(";")[:4] if "#" in part and len(part.split("#")) > 1
                )
                body_parts = [
                    f"Source: {source_common} | Timestamp: {iso_ts} | Tone: {tone}",
                    f"URL: {doc_url}",
                ]
                if persons:
                    body_parts.append(f"Persons: {persons[:300]}")
                if orgs:
                    body_parts.append(f"Organizations: {orgs[:300]}")
                if loc_names:
                    body_parts.append(f"Locations: {loc_names[:200]}")
                if themes:
                    body_parts.append(f"Themes: {themes[:400]}")
                text = "\n".join(body_parts)
                if len(text) < 90:
                    continue

                did = hashlib.sha1(f"{gkg_id}:{doc_url}".encode()).hexdigest()[:16]
                yield Document(
                    doc_id=f"gdelt15m:{date14}:{did}",
                    year=year,
                    timestamp=iso_ts,
                    source="gdelt-15m-gkg",
                    domain=Domain.NEWS,
                    title=title,
                    text=text,
                    url=doc_url,
                    causal_proof=f"gdelt-v2-15m:{date14}:{gkg_id}",
                    token_count=estimate_tokens(text),
                    time_precision="minute",
                )
                yielded += 1


class GDELT15MinConnector(BaseConnector):
    """Fetches true 15-minute-resolution GDELT 2.0 Global Knowledge Graph slices (2015-2026)."""

    name = "gdelt_15m"
    domain = Domain.NEWS
    start_year = 2015
    end_year = ANCHOR_END
    causal_proof_kind = "gdelt-v2-15m-bucket"
    throughput_tier = "bulk"
    native_precision = "minute"
    description = "GDELT 2.0 true 15-minute global news & event buckets (2015-2026)"

    def fetch_slot(self, slot_yyyymmddhhmmss: str, limit: int = 50) -> Iterator[Document]:
        """Fetch a single exact 15-minute GDELT 2.0 GKG slice (e.g. `20241105141500`)."""
        url = f"{GDELT_V2_BASE}{slot_yyyymmddhhmmss}.gkg.csv.zip"
        with PoliteHTTPClient(min_interval_sec=0.25, timeout=30.0) as client:
            resp = client.get(url)
            yield from _parse_gkg_zip(resp.content, fallback_ts=slot_yyyymmddhhmmss, limit=limit)

    def fetch_latest(self, limit: int = 25) -> Iterator[Document]:
        """Fetch the most recent 15-minute GDELT 2.0 GKG snapshot (used by the live 5m daemon)."""
        with PoliteHTTPClient(min_interval_sec=0.2, timeout=30.0) as client:
            meta = client.get(GDELT_LASTUPDATE_URL).text
            gkg_url = ""
            for line in meta.splitlines():
                parts = line.strip().split()
                if len(parts) >= 3 and parts[2].endswith(".gkg.csv.zip"):
                    gkg_url = parts[2]
                    break
            if not gkg_url:
                return
            slot = gkg_url.rsplit("/", 1)[-1].split(".")[0]
            raw = client.get(gkg_url).content
            yield from _parse_gkg_zip(raw, fallback_ts=slot, limit=limit)

    def fetch_year(self, year: int, limit: int = 20) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        per_slot = max(1, (limit + len(_DEFAULT_SAMPLE_SLOTS) - 1) // len(_DEFAULT_SAMPLE_SLOTS))
        yielded = 0
        for suffix in _DEFAULT_SAMPLE_SLOTS:
            if yielded >= limit:
                break
            slot = f"{year:04d}{suffix}"
            try:
                for doc in self.fetch_slot(slot, limit=min(per_slot, limit - yielded)):
                    if doc.year == year:
                        yield doc
                        yielded += 1
                        if yielded >= limit:
                            return
            except Exception:
                continue
