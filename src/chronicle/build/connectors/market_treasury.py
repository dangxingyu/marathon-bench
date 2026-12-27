"""US Treasury daily par yield curve connector (numeric stream only, never BPB text).

Downloads the official US Department of the Treasury daily par yield curve CSV
from `home.treasury.gov` and stores raw unadjusted daily par yields in Parquet
with strict day-precision causal availability (`YYYY-MM-DDT23:59:59Z`).

Timing / causal note:
- US Treasury publishes daily par yield curve rates at ~15:30 US Eastern (~19:30Z EDT /
  ~20:30Z EST) on US Treasury market business days, without an exact publication timestamp
  in the CSV.
- Using `time_precision = "day"` sets `available_after_epoch = YYYY-MM-DDT23:59:59Z` via
  `chronicle.build.temporal.compute_available_after_epoch`, which is strictly conservative
  (~3.5-4.5 h after publication) and guarantees zero intraday leakage.

License / terms note:
- US Department of the Treasury daily par yield curve rates are works of the US Federal
  Government and in the public domain under 17 U.S.C. § 105.
- Even so, the repository ships connectors and hashes rather than committed market data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from ..temporal import compute_available_after_epoch, epoch_to_iso

TREASURY_CSV_URL_TEMPLATE = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all"
    "?type=daily_treasury_yield_curve&field_tdr_date_value={year}&page&_format=csv"
)

_TENOR_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(Mo|Month|Yr|Year)s?\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class TreasuryYearResult:
    year: int
    csv_path: Path
    parquet_path: Path
    sha256: str
    num_rows: int
    tenors: tuple[str, ...]
    first_date: str
    last_date: str
    missing_cells: int

    def to_manifest_entry(self) -> dict[str, Any]:
        return {
            "year": self.year,
            "csv_file": self.csv_path.name,
            "parquet_file": str(self.parquet_path),
            "sha256": self.sha256,
            "num_rows": self.num_rows,
            "tenors": list(self.tenors),
            "first_date": self.first_date,
            "last_date": self.last_date,
            "missing_cells": self.missing_cells,
            "time_precision": "day",
            "availability_rule": "available_after_epoch = YYYY-MM-DDT23:59:59Z (end of UTC day)",
        }


def treasury_csv_url(year: int) -> str:
    """Return the official US Treasury daily par yield curve CSV URL for a calendar year."""
    return TREASURY_CSV_URL_TEMPLATE.format(year=year)


def normalize_tenor_column(raw_header: str) -> str:
    """Map raw Treasury CSV tenor headers like `'1 Mo'`, `'1.5 Month'`, `'10 Yr'` -> `'y_1m'`, `'y_1_5m'`, `'y_10y'`."""
    m = _TENOR_RE.match(raw_header.strip())
    if not m:
        slug = re.sub(r"[^a-z0-9]+", "_", raw_header.strip().lower()).strip("_")
        return f"y_{slug}"
    qty = m.group(1).replace(".", "_")
    unit_raw = m.group(2).lower()
    unit = "m" if unit_raw.startswith("mo") else "y"
    return f"y_{qty}{unit}"


def parse_treasury_date(raw_date: str) -> tuple[str, int]:
    """Parse `MM/DD/YYYY` (US Treasury CSV format) or `YYYY-MM-DD` into `(iso_date, year)`."""
    s = raw_date.strip()
    if "/" in s:
        dt = datetime.strptime(s, "%m/%d/%Y")
    else:
        dt = datetime.strptime(s, "%Y-%m-%d")
    return dt.strftime("%Y-%m-%d"), dt.year


def parse_treasury_yield_csv(csv_text: str, *, expected_year: int | None = None) -> tuple[pa.Table, tuple[str, ...], int]:
    """Parse US Treasury daily par yield curve CSV text into a chronologically sorted PyArrow table.

    Returns `(table, tenor_column_names, missing_cell_count)`.
    Every row is stamped with `time_precision = "day"` and
    `available_after_epoch = YYYY-MM-DDT23:59:59Z`.
    """
    cleaned = csv_text.lstrip("\ufeff")
    reader = csv.DictReader(io.StringIO(cleaned))
    if not reader.fieldnames or "Date" not in reader.fieldnames:
        raise ValueError(f"Expected 'Date' header in Treasury CSV, got {reader.fieldnames!r}")

    raw_tenor_headers = [h for h in reader.fieldnames if h and h.strip() != "Date"]
    tenor_cols = tuple(normalize_tenor_column(h) for h in raw_tenor_headers)

    rows_by_date: dict[str, tuple[str, int, str, int, list[float]]] = {}
    missing_cells = 0

    for row in reader:
        raw_date = (row.get("Date") or "").strip()
        if not raw_date:
            continue
        iso_date, yr = parse_treasury_date(raw_date)
        if expected_year is not None and yr != expected_year:
            raise ValueError(f"Unexpected year {yr} in Treasury CSV expected for {expected_year}: {raw_date!r}")

        avail_epoch = compute_available_after_epoch(f"{iso_date}T00:00:00Z", yr, precision="day")

        vals: list[float] = []
        for raw_h in raw_tenor_headers:
            cell = (row.get(raw_h) or "").strip()
            if not cell or cell.upper() in ("N/A", "NA", "ND"):
                vals.append(math.nan)
                missing_cells += 1
            else:
                vals.append(float(cell))

        rows_by_date[iso_date] = (iso_date, yr, "day", avail_epoch, vals)

    sorted_dates = sorted(rows_by_date.keys())
    data: dict[str, list[Any]] = {
        "date": [],
        "year": [],
        "time_precision": [],
        "available_after_epoch": [],
        **{col: [] for col in tenor_cols},
    }
    for d in sorted_dates:
        iso_date, yr, prec, avail_epoch, vals = rows_by_date[d]
        data["date"].append(iso_date)
        data["year"].append(yr)
        data["time_precision"].append(prec)
        data["available_after_epoch"].append(avail_epoch)
        for col, v in zip(tenor_cols, vals):
            data[col].append(v)

    schema = pa.schema(
        [
            ("date", pa.string()),
            ("year", pa.int32()),
            ("time_precision", pa.string()),
            ("available_after_epoch", pa.int64()),
            *[(col, pa.float64()) for col in tenor_cols],
        ]
    )
    return pa.Table.from_pydict(data, schema=schema), tenor_cols, missing_cells


def fetch_treasury_yield_curve(
    year: int,
    out_dir: Path,
    *,
    timeout: float = 60.0,
    force_redownload: bool = False,
    client: httpx.Client | None = None,
) -> TreasuryYearResult:
    """Download and stage US Treasury daily par yield curve rates for a calendar year."""
    dl_dir = out_dir / "downloads" / "us_treasury"
    dl_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dl_dir / f"daily_treasury_yield_curve_{year}.csv"

    if force_redownload or not csv_path.exists():
        own_client = client is None
        http = client or httpx.Client(timeout=timeout, follow_redirects=True)
        try:
            resp = http.get(treasury_csv_url(year))
            resp.raise_for_status()
            raw_bytes = resp.content
            tmp_csv = csv_path.with_suffix(".csv.tmp")
            tmp_csv.write_bytes(raw_bytes)
            tmp_csv.replace(csv_path)
        finally:
            if own_client:
                http.close()

    raw_bytes = csv_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    table, tenors, missing_cells = parse_treasury_yield_csv(
        raw_bytes.decode("utf-8"), expected_year=year
    )

    pq_dir = out_dir / "raw" / "source=us_treasury_par_yield"
    pq_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = pq_dir / f"year={year}.parquet"
    tmp_pq = parquet_path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp_pq, compression="zstd")
    tmp_pq.replace(parquet_path)

    dates = table["date"].to_pylist()
    result = TreasuryYearResult(
        year=year,
        csv_path=csv_path,
        parquet_path=parquet_path,
        sha256=sha256,
        num_rows=table.num_rows,
        tenors=tenors,
        first_date=dates[0] if dates else "",
        last_date=dates[-1] if dates else "",
        missing_cells=missing_cells,
    )

    manifest_path = pq_dir / "manifest.json"
    manifest = {
        "source": "us_treasury_daily_par_yield_curve",
        "url": treasury_csv_url(year),
        "generated_at_utc": epoch_to_iso(int(datetime.now(timezone.utc).timestamp())),
        "license_note": (
            "Public domain (17 U.S.C. § 105, US Department of the Treasury). "
            "Ship connector and manifest hashes rather than committed market data."
        ),
        "files": [result.to_manifest_entry()],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return result


def load_treasury_yields(raw_dir: Path, year: int | None = None) -> pa.Table:
    """Load staged US Treasury daily par yield curve Parquet file(s)."""
    pq_dir = raw_dir / "source=us_treasury_par_yield"
    if year is not None:
        path = pq_dir / f"year={year}.parquet"
        return pq.read_table(path)
    files = sorted(pq_dir.glob("year=*.parquet"))
    if not files:
        raise FileNotFoundError(f"No US Treasury Parquet files found in {pq_dir}")
    tables = [pq.read_table(p) for p in files]
    return pa.concat_tables(tables) if len(tables) > 1 else tables[0]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download US Treasury daily par yield curve CSV into day-precision Parquet."
    )
    parser.add_argument(
        "--year",
        type=int,
        default=2024,
        help="Calendar year to fetch (default: 2024).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/market"),
        help="Destination directory outside the git repo (default: data/market).",
    )
    parser.add_argument(
        "--force-redownload",
        action="store_true",
        help="Re-download CSV even if already cached locally.",
    )
    args = parser.parse_args(argv)

    res = fetch_treasury_yield_curve(
        args.year,
        args.out_dir,
        force_redownload=args.force_redownload,
    )
    print(
        f"US Treasury {res.year}: rows={res.num_rows} ({res.first_date}..{res.last_date}) "
        f"tenors={len(res.tenors)} missing_cells={res.missing_cells} "
        f"sha256={res.sha256[:12]}... -> {res.parquet_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
