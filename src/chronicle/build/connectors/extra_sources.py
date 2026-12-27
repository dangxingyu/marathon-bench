"""Extra multi-domain open historical connectors: OpenLibrary, DataCite, USGS Earthquakes, PyPI & Common Pile."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Iterator

from ..schema import ANCHOR_END, BASE_ERA_START, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient
from .hf_parquet import HFCommonCorpusConnector


class OpenLibraryConnector(BaseConnector):
    """Open Library historical book records, subjects & first sentences (1980-2026, zero-auth)."""

    name = "openlibrary"
    domain = Domain.WEB
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "openlibrary-first-publish-year"
    throughput_tier = "api"
    native_precision = "year"
    description = "Open Library books, subjects & opening sentences (1980-2026, zero-auth)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        with PoliteHTTPClient(min_interval_sec=0.35, timeout=20.0) as client:
            resp = client.get(
                "https://openlibrary.org/search.json",
                params={"q": f"first_publish_year:{year}", "limit": min(limit * 2, 50)},
            )
            yielded = 0
            for item in resp.json().get("docs", []):
                if yielded >= limit:
                    break
                if item.get("first_publish_year") != year:
                    continue
                key = item.get("key") or ""
                title = (item.get("title") or "").strip()
                if not key or not title:
                    continue
                authors = ", ".join((item.get("author_name") or [])[:4])
                subjects = ", ".join((item.get("subject") or [])[:8])
                first_sent = item.get("first_sentence") or []
                if isinstance(first_sent, list):
                    first_sent = " ".join(str(x) for x in first_sent[:2])
                text = (
                    f"Book ({year}): {title}"
                    + (f" by {authors}" if authors else "")
                    + (f"\nSubjects: {subjects}" if subjects else "")
                    + (f"\nOpening: {first_sent}" if first_sent else "")
                ).strip()
                if len(text) < 45:
                    continue
                wid = key.rsplit("/", 1)[-1]
                yield Document(
                    doc_id=f"openlibrary:{wid}",
                    year=year,
                    timestamp=f"{year:04d}-06-15T00:00:00Z",
                    source="openlibrary",
                    domain=self.domain,
                    title=title,
                    text=text,
                    url=f"https://openlibrary.org{key}",
                    causal_proof=f"openlibrary-pub:{wid}:{year}",
                    token_count=estimate_tokens(text),
                    time_precision="year",
                )
                yielded += 1


class DataCiteConnector(BaseConnector):
    """DataCite open research datasets, Zenodo records & software DOIs (1980-2026, zero-auth)."""

    name = "datacite"
    domain = Domain.SCIENCE
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "datacite-doi-pub-year"
    throughput_tier = "api"
    native_precision = "year"
    description = "DataCite global research datasets & software DOI descriptions (1980-2026)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        with PoliteHTTPClient(min_interval_sec=0.3, timeout=20.0) as client:
            resp = client.get(
                "https://api.datacite.org/dois",
                params={"query": f"publicationYear:{year}", "page[size]": min(limit * 3, 50)},
            )
            yielded = 0
            for item in resp.json().get("data", []):
                if yielded >= limit:
                    break
                attrs = item.get("attributes", {})
                if attrs.get("publicationYear") != year:
                    continue
                doi = attrs.get("doi") or item.get("id") or ""
                titles = attrs.get("titles") or []
                title = (titles[0].get("title") if titles else "") or ""
                descs = attrs.get("descriptions") or []
                desc = " ".join(d.get("description", "") for d in descs if d.get("description")).strip()
                if not doi or not title or len(desc) < 60:
                    continue
                pub = attrs.get("publisher") or ""
                text = f"{title}\nPublisher: {pub} ({year})\n\n{desc[:8000]}"
                yield Document(
                    doc_id=f"datacite:{doi}",
                    year=year,
                    timestamp=f"{year:04d}-06-15T00:00:00Z",
                    source="datacite",
                    domain=self.domain,
                    title=title.strip(),
                    text=text,
                    url=attrs.get("url") or f"https://doi.org/{doi}",
                    causal_proof=f"datacite-doi:{doi}:{year}",
                    token_count=estimate_tokens(text),
                    time_precision="year",
                )
                yielded += 1


class USGSEarthquakesConnector(BaseConnector):
    """USGS global seismic event catalog (1980-2026, exact UTC millisecond timestamps)."""

    name = "usgs_earthquakes"
    domain = Domain.SCIENCE
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "usgs-event-epoch-ms"
    throughput_tier = "api"
    native_precision = "second"
    description = "USGS global major earthquake catalog (1980-2026, exact UTC second precision)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        with PoliteHTTPClient(min_interval_sec=0.25, timeout=20.0) as client:
            resp = client.get(
                "https://earthquake.usgs.gov/fdsnws/event/1/query",
                params={
                    "format": "geojson",
                    "starttime": f"{year}-01-01",
                    "endtime": f"{year}-12-31",
                    "minmagnitude": 6.0,
                    "limit": min(limit, 100),
                },
            )
            for feat in resp.json().get("features", [])[:limit]:
                fid = feat.get("id")
                props = feat.get("properties", {})
                geom = feat.get("geometry", {})
                t_ms = props.get("time")
                if not fid or t_ms is None:
                    continue
                dt = datetime.fromtimestamp(t_ms / 1000.0, tz=timezone.utc)
                if dt.year != year:
                    continue
                iso_ts = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                mag = props.get("mag")
                place = props.get("place") or "Unknown location"
                coords = geom.get("coordinates") or [0, 0, 0]
                title = f"M{mag} Earthquake — {place} ({iso_ts[:10]})"
                text = (
                    f"Seismic Event {fid}: Magnitude {mag} earthquake recorded at {iso_ts} "
                    f"near {place} (lat={coords[1]:.3f}, lon={coords[0]:.3f}, depth={coords[2]:.1f} km)."
                )
                yield Document(
                    doc_id=f"usgs:{fid}",
                    year=year,
                    timestamp=iso_ts,
                    source="usgs-earthquakes",
                    domain=self.domain,
                    title=title,
                    text=text,
                    url=props.get("url") or "",
                    causal_proof=f"usgs-epoch:{fid}:{iso_ts}",
                    token_count=estimate_tokens(text),
                    time_precision="second",
                )


DEFAULT_PYPI_PACKAGES = [
    "numpy", "scipy", "requests", "django", "flask", "pandas", "scikit-learn",
    "torch", "transformers", "fastapi", "pydantic", "pytest", "matplotlib", "celery",
]


class PyPIReleasesConnector(BaseConnector):
    """PyPI historical package release timeline (2003-2026) with exact second-level upload timestamps."""

    name = "pypi_releases"
    domain = Domain.CODE
    start_year = 2003
    end_year = ANCHOR_END
    causal_proof_kind = "pypi-upload-time-iso"
    throughput_tier = "api"
    native_precision = "second"
    description = "PyPI historical Python/ML package releases (2003-2026, exact upload_time_iso_8601)"

    def __init__(self, packages: list[str] | None = None) -> None:
        self.packages = packages or DEFAULT_PYPI_PACKAGES
        self._pkg_cache: dict[str, dict] = {}

    def _get_pkg(self, client: PoliteHTTPClient, pkg: str) -> dict:
        if pkg not in self._pkg_cache:
            self._pkg_cache[pkg] = client.get(f"https://pypi.org/pypi/{pkg}/json").json()
        return self._pkg_cache[pkg]

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        with PoliteHTTPClient(min_interval_sec=0.2, timeout=20.0) as client:
            for pkg in self.packages:
                if yielded >= limit:
                    break
                try:
                    data = self._get_pkg(client, pkg)
                except Exception:
                    continue
                summary = (data.get("info", {}).get("summary") or "").strip()
                releases = data.get("releases", {})
                for ver, files in releases.items():
                    if yielded >= limit:
                        break
                    if not files:
                        continue
                    up = str(files[0].get("upload_time_iso_8601") or "")
                    if len(up) < 19 or not up[:4].isdigit() or int(up[:4]) != year:
                        continue
                    iso_ts = up[:19] + "Z"
                    title = f"PyPI release: {pkg} {ver} ({iso_ts[:10]})"
                    text = f"Python package {pkg} version {ver} was released to PyPI at {iso_ts}. Summary: {summary}"
                    slug = hashlib.sha1(f"{pkg}:{ver}".encode()).hexdigest()[:10]
                    yield Document(
                        doc_id=f"pypi:{pkg}:{ver}:{slug}",
                        year=year,
                        timestamp=iso_ts,
                        source="pypi",
                        domain=self.domain,
                        title=title,
                        text=text,
                        url=f"https://pypi.org/project/{pkg}/{ver}/",
                        causal_proof=f"pypi-upload:{pkg}:{ver}:{iso_ts}",
                        token_count=estimate_tokens(text),
                        time_precision="second",
                    )
                    yielded += 1
                    break  # 1 representative release per package per year for diversity


class HFCommonPileConnector(HFCommonCorpusConnector):
    """Streams Common Pile v0.1 (8TB openly licensed corpus) via HTTP Range Parquet (1980-2026)."""

    name = "hf_common_pile"
    domain = Domain.WEB
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "common-pile-pub-year"
    throughput_tier = "bulk"
    native_precision = "year"
    description = "Common Pile v0.1 (8TB public-domain & open-license corpus) via HTTP Range Parquet"

    def __init__(self, max_shards_to_scan: int = 3, max_row_groups_per_shard: int = 2) -> None:
        super().__init__(
            repo_id="common-pile/comma_v0.1_training_dataset",
            max_shards_to_scan=max_shards_to_scan,
            max_row_groups_per_shard=max_row_groups_per_shard,
        )
