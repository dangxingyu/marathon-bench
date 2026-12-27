"""Binance spot 1-minute klines connector (numeric stream only, never BPB text).

Downloads monthly spot 1-minute kline ZIP archives and `.CHECKSUM` files from
`data.binance.vision`, verifies SHA-256 integrity, guards against the 2025
millisecond -> microsecond timestamp unit switch, and stores raw unadjusted
OHLCV bars in Parquet with strict causal availability:

    bar_close_epoch       = open_epoch + 60
    available_after_epoch = bar_close_epoch + margin_sec   (default margin_sec = 1)

License / terms note:
- Ship this connector and manifest hashes only; NEVER commit or redistribute
  downloaded Binance market data in the repository.
- Binance Public Data (`data.binance.vision`) is provided for informational /
  research use under Binance's Terms of Use (redistribution restricted).
"""

from __future__ import annotations

import argparse
import calendar
import csv
import hashlib
import hmac
import io
import json
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..temporal import epoch_to_iso

BINANCE_VISION_BASE_URL = "https://data.binance.vision/data/spot/monthly/klines"
DEFAULT_SYMBOLS: tuple[str, ...] = ("BTCUSDT", "ETHUSDT")
DEFAULT_MONTHS: tuple[str, ...] = ("2024-07", "2024-08")
BAR_DURATION_SEC = 60
DEFAULT_AVAILABILITY_MARGIN_SEC = 1

# Valid UTC epoch bounds (2000-01-01 to 2100-01-01) for millisecond vs microsecond guard.
_MIN_VALID_EPOCH_SEC = 946_684_800
_MAX_VALID_EPOCH_SEC = 4_102_444_800

TimestampUnit = Literal["ms", "us"]


class ChecksumMismatchError(ValueError):
    """Raised when a downloaded Binance ZIP fails `.CHECKSUM` SHA-256 verification."""


class TimestampUnitError(ValueError):
    """Raised when a Binance timestamp falls outside valid ms/us epoch bounds."""


@dataclass(frozen=True)
class BinanceMonthResult:
    symbol: str
    year: int
    month: int
    zip_path: Path
    checksum_path: Path
    parquet_path: Path
    sha256: str
    timestamp_unit: TimestampUnit
    expected_slots: int
    observed_bars: int
    missing_slots: int
    duplicate_bars: int
    out_of_month_bars: int
    gap_open_epochs: tuple[int, ...]

    @property
    def has_gaps(self) -> bool:
        return self.missing_slots > 0

    def to_manifest_entry(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "month": f"{self.year:04d}-{self.month:02d}",
            "zip_file": self.zip_path.name,
            "parquet_file": str(self.parquet_path),
            "sha256": self.sha256,
            "timestamp_unit": self.timestamp_unit,
            "expected_slots": self.expected_slots,
            "observed_bars": self.observed_bars,
            "missing_slots": self.missing_slots,
            "has_gaps": self.has_gaps,
            "duplicate_bars": self.duplicate_bars,
            "out_of_month_bars": self.out_of_month_bars,
            "gap_open_epochs": list(self.gap_open_epochs),
        }


def kline_monthly_urls(symbol: str, year: int, month: int, interval: str = "1m") -> tuple[str, str]:
    """Return `(zip_url, checksum_url)` on `data.binance.vision` for a spot monthly archive."""
    sym = symbol.upper()
    filename = f"{sym}-{interval}-{year:04d}-{month:02d}.zip"
    zip_url = f"{BINANCE_VISION_BASE_URL}/{sym}/{interval}/{filename}"
    return zip_url, f"{zip_url}.CHECKSUM"


def detect_timestamp_unit(raw_ts: int) -> TimestampUnit:
    """Detect whether a raw Binance spot kline integer timestamp is milliseconds or microseconds.

    Binance spot klines switched from millisecond (13-digit, ~1.7e12) timestamps to
    microsecond (16-digit, ~1.7e15) timestamps starting 2025-01-01. Any timestamp outside
    the 2000-2100 UTC bounds for either unit (e.g., seconds or nanoseconds) is rejected.
    """
    if isinstance(raw_ts, bool) or not isinstance(raw_ts, (int, np.integer)):
        raise TimestampUnitError(f"Timestamp must be an integer, got {type(raw_ts).__name__}")
    val = int(raw_ts)
    if _MIN_VALID_EPOCH_SEC * 1_000 <= val < _MAX_VALID_EPOCH_SEC * 1_000:
        return "ms"
    if _MIN_VALID_EPOCH_SEC * 1_000_000 <= val < _MAX_VALID_EPOCH_SEC * 1_000_000:
        return "us"
    raise TimestampUnitError(
        f"Raw Binance timestamp {val} is neither a valid 2000-2100 millisecond nor microsecond epoch"
    )


def binance_ts_to_epoch_sec(raw_ts: int) -> tuple[int, TimestampUnit]:
    """Convert a raw Binance ms or us timestamp into `(epoch_seconds, unit)`."""
    unit = detect_timestamp_unit(raw_ts)
    divisor = 1_000 if unit == "ms" else 1_000_000
    return int(raw_ts) // divisor, unit


def parse_checksum_text(text: str, expected_filename: str | None = None) -> str:
    """Parse a Binance `.CHECKSUM` file (`<sha256>  <filename>`) and return lowercase SHA-256 hex."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ChecksumMismatchError("Empty .CHECKSUM file")
    parts = lines[0].split()
    digest = parts[0].lower()
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ChecksumMismatchError(f"Malformed SHA-256 digest in .CHECKSUM: {parts[0]!r}")
    if expected_filename is not None and len(parts) >= 2:
        listed_name = Path(parts[1]).name
        if listed_name != Path(expected_filename).name:
            raise ChecksumMismatchError(
                f".CHECKSUM filename mismatch: expected {expected_filename!r}, got {listed_name!r}"
            )
    return digest


def compute_sha256_file(path: Path) -> str:
    """Stream-compute lowercase SHA-256 hex digest of a local file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_file_checksum(zip_path: Path, checksum_path: Path) -> str:
    """Verify `zip_path` against `checksum_path`, returning the verified SHA-256 hex digest."""
    expected = parse_checksum_text(
        checksum_path.read_text(encoding="utf-8"),
        expected_filename=zip_path.name,
    )
    actual = compute_sha256_file(zip_path)
    if not hmac.compare_digest(actual, expected):
        raise ChecksumMismatchError(
            f"SHA-256 mismatch for {zip_path.name}: expected {expected}, got {actual}"
        )
    return actual


def expected_month_slot_bounds(year: int, month: int) -> tuple[int, int, int]:
    """Return `(month_start_epoch, month_end_epoch_exclusive, expected_1m_slots)`."""
    days = calendar.monthrange(year, month)[1]
    start_dt = datetime(year, month, 1, 0, 0, 0, tzinfo=timezone.utc)
    start_epoch = int(start_dt.timestamp())
    expected_slots = days * 1440
    end_epoch = start_epoch + expected_slots * BAR_DURATION_SEC
    return start_epoch, end_epoch, expected_slots


def audit_monthly_bars(open_epochs: np.ndarray, year: int, month: int) -> dict[str, Any]:
    """Audit completeness of 1-minute bar `open_epoch` values for a UTC calendar month.

    A 31-day month has exactly `31 * 1440 = 44,640` one-minute slots.
    """
    start_epoch, end_epoch, expected_slots = expected_month_slot_bounds(year, month)
    arr = np.asarray(open_epochs, dtype=np.int64)
    in_month = arr[(arr >= start_epoch) & (arr < end_epoch)]
    out_of_month = int(arr.size - in_month.size)

    # Check alignment to 60s slot grid.
    aligned_mask = ((in_month - start_epoch) % BAR_DURATION_SEC) == 0
    if not np.all(aligned_mask):
        bad = in_month[~aligned_mask][:5].tolist()
        raise ValueError(f"Unaligned 1m bar open_epoch values in {year:04d}-{month:02d}: {bad}")

    unique_slots = np.unique(in_month)
    duplicate_bars = int(in_month.size - unique_slots.size)

    present = np.zeros(expected_slots, dtype=bool)
    if unique_slots.size > 0:
        idx = (unique_slots - start_epoch) // BAR_DURATION_SEC
        present[idx] = True

    missing_idx = np.flatnonzero(~present)
    gap_open_epochs = tuple(int(start_epoch + int(i) * BAR_DURATION_SEC) for i in missing_idx)

    return {
        "month_start_epoch": start_epoch,
        "month_end_epoch": end_epoch,
        "expected_slots": expected_slots,
        "observed_bars": int(unique_slots.size),
        "missing_slots": int(missing_idx.size),
        "has_gaps": bool(missing_idx.size > 0),
        "duplicate_bars": duplicate_bars,
        "out_of_month_bars": out_of_month,
        "gap_open_epochs": gap_open_epochs,
    }


BARS_ARROW_SCHEMA = pa.schema(
    [
        ("symbol", pa.string()),
        ("open_epoch", pa.int64()),
        ("close_epoch", pa.int64()),
        ("available_after_epoch", pa.int64()),
        ("open", pa.float64()),
        ("high", pa.float64()),
        ("low", pa.float64()),
        ("close", pa.float64()),
        ("volume", pa.float64()),
        ("quote_volume", pa.float64()),
        ("trades", pa.int64()),
        ("taker_buy_base_volume", pa.float64()),
        ("taker_buy_quote_volume", pa.float64()),
        ("source_unit", pa.string()),
    ]
)


def parse_binance_klines_csv(
    csv_text: str,
    symbol: str,
    *,
    margin_sec: int = DEFAULT_AVAILABILITY_MARGIN_SEC,
) -> tuple[pa.Table, TimestampUnit]:
    """Parse Binance spot 1-minute kline CSV text into a sorted, deduplicated raw PyArrow table.

    Each row's `open_time` and `close_time` are validated by the millisecond/microsecond guard.
    `close_epoch = open_epoch + 60` and `available_after_epoch = close_epoch + margin_sec`.
    """
    if margin_sec < 0:
        raise ValueError(f"margin_sec must be non-negative, got {margin_sec}")

    sym = symbol.upper()
    rows_by_open: dict[int, tuple[Any, ...]] = {}
    detected_unit: TimestampUnit | None = None

    reader = csv.reader(io.StringIO(csv_text))
    for line_no, row in enumerate(reader, start=1):
        if not row or not row[0].strip():
            continue
        # Skip optional header row if present in future Binance files.
        if line_no == 1 and not row[0].strip().lstrip("-").isdigit():
            continue
        if len(row) < 11:
            raise ValueError(f"Malformed kline row at line {line_no}: expected >= 11 columns, got {len(row)}")

        raw_open = int(row[0].strip())
        raw_close = int(row[6].strip())

        open_epoch, open_unit = binance_ts_to_epoch_sec(raw_open)
        close_unit = detect_timestamp_unit(raw_close)
        if open_unit != close_unit:
            raise TimestampUnitError(
                f"Line {line_no}: open_time unit ({open_unit}) != close_time unit ({close_unit})"
            )
        if detected_unit is None:
            detected_unit = open_unit
        elif detected_unit != open_unit:
            raise TimestampUnitError(
                f"Line {line_no}: mixed timestamp units in one file ({detected_unit} vs {open_unit})"
            )

        divisor = 1_000 if open_unit == "ms" else 1_000_000
        if raw_open % divisor != 0 or open_epoch % BAR_DURATION_SEC != 0:
            raise ValueError(
                f"Line {line_no}: open_time {raw_open} ({open_unit}) is not aligned to a 60s UTC bar boundary"
            )
        bar_span_units = raw_close - raw_open
        if bar_span_units < 0 or bar_span_units >= BAR_DURATION_SEC * divisor:
            raise ValueError(
                f"Line {line_no}: invalid 1m bar span close_time - open_time = {bar_span_units} ({open_unit})"
            )

        close_epoch = open_epoch + BAR_DURATION_SEC
        available_after_epoch = close_epoch + margin_sec

        o = float(row[1])
        h = float(row[2])
        low = float(row[3])
        c = float(row[4])
        vol = float(row[5])
        qvol = float(row[7])
        trades = int(row[8])
        tb_base = float(row[9])
        tb_quote = float(row[10])

        rows_by_open[open_epoch] = (
            sym,
            open_epoch,
            close_epoch,
            available_after_epoch,
            o,
            h,
            low,
            c,
            vol,
            qvol,
            trades,
            tb_base,
            tb_quote,
            open_unit,
        )

    if detected_unit is None:
        return pa.Table.from_pydict({f.name: [] for f in BARS_ARROW_SCHEMA}, schema=BARS_ARROW_SCHEMA), "ms"

    sorted_opens = sorted(rows_by_open.keys())
    cols: dict[str, list[Any]] = {f.name: [] for f in BARS_ARROW_SCHEMA}
    field_names = [f.name for f in BARS_ARROW_SCHEMA]
    for op in sorted_opens:
        rec = rows_by_open[op]
        for name, val in zip(field_names, rec):
            cols[name].append(val)

    table = pa.Table.from_pydict(cols, schema=BARS_ARROW_SCHEMA)
    return table, detected_unit


def parse_binance_klines_zip(
    zip_path: Path,
    symbol: str,
    *,
    margin_sec: int = DEFAULT_AVAILABILITY_MARGIN_SEC,
) -> tuple[pa.Table, TimestampUnit]:
    """Read and parse the CSV inside a Binance spot 1m kline ZIP archive."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError(f"Expected exactly 1 CSV inside {zip_path.name}, found {csv_names}")
        csv_bytes = zf.read(csv_names[0])
    return parse_binance_klines_csv(csv_bytes.decode("utf-8"), symbol, margin_sec=margin_sec)


def download_binance_klines_month(
    symbol: str,
    year: int,
    month: int,
    out_dir: Path,
    *,
    margin_sec: int = DEFAULT_AVAILABILITY_MARGIN_SEC,
    timeout: float = 60.0,
    force_redownload: bool = False,
    client: httpx.Client | None = None,
) -> BinanceMonthResult:
    """Download, verify `.CHECKSUM`, parse, audit, and write Parquet for one Binance spot 1m month."""
    sym = symbol.upper()
    zip_url, checksum_url = kline_monthly_urls(sym, year, month)
    dl_dir = out_dir / "downloads" / "binance_spot" / sym / "1m"
    dl_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{sym}-1m-{year:04d}-{month:02d}.zip"
    zip_path = dl_dir / filename
    checksum_path = dl_dir / f"{filename}.CHECKSUM"

    need_download = force_redownload or not (zip_path.exists() and checksum_path.exists())
    if not need_download:
        # Always verify cached files against their checksum before trusting them.
        sha256 = verify_file_checksum(zip_path, checksum_path)
    else:
        own_client = client is None
        http = client or httpx.Client(timeout=timeout, follow_redirects=True)
        try:
            cs_resp = http.get(checksum_url)
            cs_resp.raise_for_status()
            checksum_text = cs_resp.text
            expected_sha = parse_checksum_text(checksum_text, expected_filename=filename)

            tmp_zip = zip_path.with_suffix(".zip.tmp")
            with http.stream("GET", zip_url) as resp:
                resp.raise_for_status()
                hasher = hashlib.sha256()
                with tmp_zip.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1 << 18):
                        fh.write(chunk)
                        hasher.update(chunk)
            actual_sha = hasher.hexdigest()
            if not hmac.compare_digest(actual_sha, expected_sha):
                tmp_zip.unlink(missing_ok=True)
                raise ChecksumMismatchError(
                    f"Downloaded {filename} failed SHA-256 verification: "
                    f"expected {expected_sha}, got {actual_sha}"
                )
            tmp_zip.replace(zip_path)
            checksum_path.write_text(checksum_text, encoding="utf-8")
            sha256 = actual_sha
        finally:
            if own_client:
                http.close()

    table, unit = parse_binance_klines_zip(zip_path, sym, margin_sec=margin_sec)
    open_epochs = table["open_epoch"].to_numpy(zero_copy_only=False)
    audit = audit_monthly_bars(open_epochs, year, month)

    parquet_dir = out_dir / "raw" / "source=binance_spot" / f"symbol={sym}"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = parquet_dir / f"{year:04d}-{month:02d}.parquet"
    tmp_pq = parquet_path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp_pq, compression="zstd")
    tmp_pq.replace(parquet_path)

    return BinanceMonthResult(
        symbol=sym,
        year=year,
        month=month,
        zip_path=zip_path,
        checksum_path=checksum_path,
        parquet_path=parquet_path,
        sha256=sha256,
        timestamp_unit=unit,
        expected_slots=audit["expected_slots"],
        observed_bars=audit["observed_bars"],
        missing_slots=audit["missing_slots"],
        duplicate_bars=audit["duplicate_bars"],
        out_of_month_bars=audit["out_of_month_bars"],
        gap_open_epochs=audit["gap_open_epochs"],
    )


def fetch_binance_spot_klines(
    out_dir: Path,
    *,
    symbols: Sequence[str] = DEFAULT_SYMBOLS,
    months: Sequence[str] = DEFAULT_MONTHS,
    margin_sec: int = DEFAULT_AVAILABILITY_MARGIN_SEC,
    force_redownload: bool = False,
) -> list[BinanceMonthResult]:
    """Download and stage raw unadjusted 1m Binance spot klines for the given symbols and months."""
    results: list[BinanceMonthResult] = []
    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        for sym in symbols:
            for ym in months:
                y_str, m_str = ym.strip().split("-")
                res = download_binance_klines_month(
                    sym,
                    int(y_str),
                    int(m_str),
                    out_dir,
                    margin_sec=margin_sec,
                    force_redownload=force_redownload,
                    client=client,
                )
                results.append(res)

    manifest_path = out_dir / "raw" / "source=binance_spot" / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": "binance_spot_klines_1m",
        "base_url": BINANCE_VISION_BASE_URL,
        "bar_duration_sec": BAR_DURATION_SEC,
        "availability_margin_sec": margin_sec,
        "availability_rule": "available_after_epoch = open_epoch + 60 + availability_margin_sec",
        "generated_at_utc": epoch_to_iso(int(datetime.now(timezone.utc).timestamp())),
        "license_note": (
            "Binance Public Data (data.binance.vision): informational/research use under Binance Terms; "
            "do not commit or redistribute raw market data."
        ),
        "files": [r.to_manifest_entry() for r in results],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return results


def load_binance_bars(raw_dir: Path, symbol: str) -> pa.Table:
    """Load and chronologically concatenate all monthly Parquet files for a symbol."""
    sym_dir = raw_dir / "source=binance_spot" / f"symbol={symbol.upper()}"
    files = sorted(sym_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Binance Parquet files found in {sym_dir}")
    tables = [pq.read_table(p) for p in files]
    combined = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
    order = np.argsort(combined["open_epoch"].to_numpy(zero_copy_only=False), kind="mergesort")
    return combined.take(pa.array(order, type=pa.int64()))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download & verify Binance spot 1m klines into raw unadjusted Parquet bars."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/market"),
        help="Destination directory outside the git repo (default: data/market).",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=list(DEFAULT_SYMBOLS),
        help="Spot trading pairs to fetch (default: BTCUSDT ETHUSDT).",
    )
    parser.add_argument(
        "--months",
        nargs="+",
        default=list(DEFAULT_MONTHS),
        help="UTC months YYYY-MM to fetch (default: 2024-07 2024-08).",
    )
    parser.add_argument(
        "--margin-sec",
        type=int,
        default=DEFAULT_AVAILABILITY_MARGIN_SEC,
        help="Availability safety margin in seconds after bar close (default: 1).",
    )
    parser.add_argument(
        "--force-redownload",
        action="store_true",
        help="Re-download files even if already cached locally.",
    )
    args = parser.parse_args(argv)

    results = fetch_binance_spot_klines(
        args.out_dir,
        symbols=args.symbols,
        months=args.months,
        margin_sec=args.margin_sec,
        force_redownload=args.force_redownload,
    )
    for r in results:
        print(
            f"{r.symbol} {r.year:04d}-{r.month:02d}: unit={r.timestamp_unit} "
            f"bars={r.observed_bars}/{r.expected_slots} missing={r.missing_slots} "
            f"sha256={r.sha256[:12]}... -> {r.parquet_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
