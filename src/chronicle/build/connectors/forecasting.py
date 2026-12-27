"""Forecasting, prediction markets & real-time macroeconomic connectors (Polymarket, Manifold, Kalshi, ALFRED, ECB)."""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from typing import Iterator

from ..schema import ANCHOR_END, BASE_ERA_START, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient


class PolymarketConnector(BaseConnector):
    """Polymarket Gamma API resolved prediction markets (2020-2026, exact second precision)."""

    name = "polymarket"
    domain = Domain.FINANCE
    start_year = 2020
    end_year = ANCHOR_END
    causal_proof_kind = "polymarket-created-closed-ts"
    throughput_tier = "api"
    native_precision = "second"
    description = "Polymarket prediction market questions & resolutions (2020-2026, exact Perplexity eval style)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        with PoliteHTTPClient(min_interval_sec=0.3, timeout=20.0) as client:
            resp = client.get(
                "https://gamma-api.polymarket.com/markets",
                params={
                    "closed": "true",
                    "start_date_min": f"{year}-01-01T00:00:00Z",
                    "start_date_max": f"{year}-12-31T23:59:59Z",
                    "limit": min(limit * 3, 100),
                },
            )
            markets = resp.json() if isinstance(resp.json(), list) else []
            for m in markets:
                if yielded >= limit:
                    break
                mid = m.get("id")
                q = (m.get("question") or "").strip()
                desc = (m.get("description") or "").strip()
                created = str(m.get("createdAt") or m.get("startDate") or "")
                if not mid or not q or len(created) < 19 or not created[:4].isdigit() or int(created[:4]) != year:
                    continue
                iso_ts = created[:19] + "Z"
                end_dt = str(m.get("endDate") or "")
                # Store the question & resolution rules strictly as posed at `createdAt` (no future outcome leak!)
                text = f"Prediction Market Question ({iso_ts}): {q}\nTarget Resolution Date: {end_dt}\n\n{desc[:4000]}".strip()
                if len(text) < 50:
                    continue
                yield Document(
                    doc_id=f"polymarket:{mid}",
                    year=year,
                    timestamp=iso_ts,
                    source="polymarket",
                    domain=self.domain,
                    title=q,
                    text=text,
                    url=f"https://polymarket.com/event/{m.get('slug', '')}",
                    causal_proof=f"polymarket-created:{mid}:{iso_ts}",
                    token_count=estimate_tokens(text),
                    time_precision="second",
                )
                yielded += 1


class ManifoldConnector(BaseConnector):
    """Manifold Markets forecasting questions (2021-2026, exact ms/second precision)."""

    name = "manifold"
    domain = Domain.FORUM
    start_year = 2021
    end_year = ANCHOR_END
    causal_proof_kind = "manifold-created-epoch-ms"
    throughput_tier = "api"
    native_precision = "second"
    description = "Manifold Markets science, tech & policy forecasting questions (2021-2026, second-level)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        seen_ids: set[str] = set()
        # Query search-markets across topic terms + year so historical years (2021-2026) are retrieved directly
        queries = [str(year), f"{year} election", f"{year} AI", f"{year} economy", ""]
        with PoliteHTTPClient(min_interval_sec=0.3, timeout=20.0) as client:
            for term in queries:
                if yielded >= limit:
                    break
                params: dict[str, object] = {"term": term, "limit": min(max(limit * 4, 40), 100), "sort": "liquidity"}
                if year < ANCHOR_END:
                    params["filter"] = "resolved"
                try:
                    resp = client.get("https://api.manifold.markets/v0/search-markets", params=params)
                    items = resp.json()
                except Exception:
                    continue
                if not isinstance(items, list) or not items:
                    continue
                for m in items:
                    if yielded >= limit:
                        break
                    cts = m.get("createdTime")
                    mid = m.get("id")
                    q = (m.get("question") or "").strip()
                    if not cts or not mid or mid in seen_ids or not q:
                        continue
                    dt = datetime.fromtimestamp(cts / 1000.0, tz=timezone.utc)
                    if dt.year != year:
                        continue
                    seen_ids.add(mid)
                    iso_ts = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                    text_desc = (m.get("textDescription") or "").strip()[:4000]
                    body = f"Manifold Forecast ({iso_ts}): {q}\n\n{text_desc}".strip() if text_desc else (
                        f"Manifold Forecasting Question created at {iso_ts}: {q} (Mechanism: {m.get('outcomeType', 'BINARY')})."
                    )
                    yield Document(
                        doc_id=f"manifold:{mid}",
                        year=year,
                        timestamp=iso_ts,
                        source="manifold-markets",
                        domain=self.domain,
                        title=q,
                        text=body,
                        url=m.get("url") or f"https://manifold.markets/market/{mid}",
                        causal_proof=f"manifold-created:{mid}:{cts}",
                        token_count=estimate_tokens(body),
                        time_precision="second",
                    )
                    yielded += 1


class KalshiConnector(BaseConnector):
    """Kalshi CFTC-regulated event & macroeconomic markets (2021-2026, exact second precision)."""

    name = "kalshi"
    domain = Domain.FINANCE
    start_year = 2021
    end_year = ANCHOR_END
    causal_proof_kind = "kalshi-open-time"
    throughput_tier = "api"
    native_precision = "second"
    description = "Kalshi regulated macroeconomic & event contract specifications (2021-2026, second-level)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        start_ts = int(datetime(year, 1, 1, tzinfo=timezone.utc).timestamp())
        end_ts = int(datetime(year, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp())
        yielded = 0
        with PoliteHTTPClient(min_interval_sec=0.3, timeout=20.0) as client:
            resp = client.get(
                "https://api.elections.kalshi.com/trade-api/v2/markets",
                params={"min_close_ts": start_ts, "max_close_ts": end_ts, "limit": min(limit * 3, 100)},
            )
            for m in resp.json().get("markets", []):
                if yielded >= limit:
                    break
                ticker = m.get("ticker")
                title = (m.get("title") or "").strip()
                open_time = str(m.get("open_time") or m.get("created_time") or "")
                if not ticker or not title or len(open_time) < 19 or not open_time[:4].isdigit():
                    continue
                if int(open_time[:4]) != year:
                    continue
                iso_ts = open_time[:19] + "Z"
                rules = (m.get("rules_primary") or "").strip()
                text = f"Kalshi Contract {ticker} ({iso_ts}): {title}\n\n{rules}".strip()
                if len(text) < 50:
                    continue
                yield Document(
                    doc_id=f"kalshi:{ticker}",
                    year=year,
                    timestamp=iso_ts,
                    source="kalshi",
                    domain=self.domain,
                    title=f"{ticker}: {title}",
                    text=text,
                    url=f"https://kalshi.com/markets/{ticker}",
                    causal_proof=f"kalshi-open:{ticker}:{iso_ts}",
                    token_count=estimate_tokens(text),
                    time_precision="second",
                )
                yielded += 1


DEFAULT_ALFRED_SERIES: list[tuple[str, str]] = [
    ("GDPC1", "Real Gross Domestic Product (Billions of Chained Dollars)"),
    ("CPIAUCSL", "Consumer Price Index for All Urban Consumers"),
    ("UNRATE", "US Unemployment Rate (%)"),
    ("FEDFUNDS", "Effective Federal Funds Rate (%)"),
    ("INDPRO", "Industrial Production Index"),
]


class ALFREDMacroConnector(BaseConnector):
    """St. Louis Fed ALFRED Real-Time Macroeconomic Vintages (1980-2026): ZERO revision lookahead bias!"""

    name = "alfred_macro"
    domain = Domain.FINANCE
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "alfred-vintage-date"
    throughput_tier = "api"
    native_precision = "day"
    description = "St. Louis Fed ALFRED point-in-time macro vintages (1980-2026, zero GDP/CPI revision leakage)"

    def __init__(
        self,
        series: list[tuple[str, str]] | None = None,
        vintage_dates: list[str] | None = None,
    ) -> None:
        self.series = series or DEFAULT_ALFRED_SERIES
        self.vintage_dates = vintage_dates

    def fetch_vintage(
        self,
        vintage_date: str,
        limit: int | None = None,
        client: PoliteHTTPClient | None = None,
    ) -> Iterator[Document]:
        """Fetch zero-revision ALFRED macro snapshots strictly as known on `vintage_date` (`YYYY-MM-DD`)."""
        if len(vintage_date) < 10 or not vintage_date[:4].isdigit():
            return
        year = int(vintage_date[:4])
        if not self.supports_year(year):
            return

        def _iter(http: PoliteHTTPClient) -> Iterator[Document]:
            yielded = 0
            for sid, label in self.series:
                if limit is not None and yielded >= limit:
                    break
                try:
                    resp = http.get(
                        "https://alfred.stlouisfed.org/graph/alfredgraph.csv",
                        params={"id": sid, "vintage_date": vintage_date},
                    )
                    rows = list(csv.reader(io.StringIO(resp.text)))
                except Exception:
                    continue
                if len(rows) < 3:
                    continue
                # Keep observations from the trailing 3 years as known on `vintage_date` (zero lookahead!)
                recent_obs = [
                    f"{r[0]}: {r[1]}"
                    for r in rows[1:]
                    if len(r) >= 2
                    and r[1] not in ("", ".")
                    and r[0][:4].isdigit()
                    and (year - 2) <= int(r[0][:4]) <= year
                    and r[0][:10] <= vintage_date[:10]
                ]
                if not recent_obs:
                    continue
                title = f"ALFRED Vintage Macro Release ({vintage_date}): {sid} — {label}"
                text = (
                    f"{title}\n"
                    f"Point-in-time vintage strictly as published on {vintage_date} (zero subsequent revisions):\n"
                    + "\n".join(recent_obs[-24:])
                )
                yield Document(
                    doc_id=f"alfred:{sid}:{vintage_date}",
                    year=year,
                    timestamp=f"{vintage_date}T13:30:00Z",
                    source="alfred-stlouisfed",
                    domain=self.domain,
                    title=title,
                    text=text,
                    url=f"https://alfred.stlouisfed.org/series?id={sid}",
                    causal_proof=f"alfred-vintage:{sid}:{vintage_date}",
                    token_count=estimate_tokens(text),
                    time_precision="day",
                )
                yielded += 1

        if client is not None:
            yield from _iter(client)
        else:
            with PoliteHTTPClient(min_interval_sec=0.35, timeout=20.0) as own_client:
                yield from _iter(own_client)

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        if self.vintage_dates is not None:
            dates = [vd for vd in self.vintage_dates if vd.startswith(f"{year:04d}-")]
        else:
            # Default to exact vintage as known on Dec 15 of `year` (backward-compatible)
            dates = [f"{year:04d}-12-15"]
        if not dates:
            return

        yielded = 0
        with PoliteHTTPClient(min_interval_sec=0.35, timeout=20.0) as client:
            for vintage_date in dates:
                if yielded >= limit:
                    break
                for doc in self.fetch_vintage(vintage_date, limit=limit - yielded, client=client):
                    yield doc
                    yielded += 1
                    if yielded >= limit:
                        return


class ECBSpeechesConnector(BaseConnector):
    """European Central Bank All-Speeches bulk CSV (1997-2026): full-text monetary policy speeches."""

    name = "ecb_speeches"
    domain = Domain.FINANCE
    start_year = 1997
    end_year = ANCHOR_END
    causal_proof_kind = "ecb-speech-date"
    throughput_tier = "bulk"
    native_precision = "day"
    description = "European Central Bank full-text policy speeches CSV (1997-2026, zero-auth bulk)"

    def __init__(self, max_chars: int = 25_000) -> None:
        self.max_chars = max_chars
        self._by_year_cache: dict[int, list[dict[str, str]]] | None = None

    def _load_csv(self) -> dict[int, list[dict[str, str]]]:
        if self._by_year_cache is not None:
            return self._by_year_cache
        by_year: dict[int, list[dict[str, str]]] = {}
        csv.field_size_limit(10_000_000)
        with PoliteHTTPClient(min_interval_sec=0.2, timeout=45.0) as client:
            resp = client.get("https://www.ecb.europa.eu/press/key/shared/data/all_ECB_speeches.csv")
            reader = csv.DictReader(io.StringIO(resp.text), delimiter="|")
            for row in reader:
                dt = (row.get("date") or "").strip()
                contents = (row.get("contents") or "").strip()
                if len(dt) < 4 or not dt[:4].isdigit() or len(contents) < 200:
                    continue
                y = int(dt[:4])
                if self.start_year <= y <= self.end_year:
                    by_year.setdefault(y, []).append(row)
        self._by_year_cache = by_year
        return by_year

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        rows = self._load_csv().get(year, [])[:limit]
        for idx, row in enumerate(rows):
            dt = (row.get("date") or f"{year}-06-15").strip()
            speakers = (row.get("speakers") or "ECB").strip()
            title = (row.get("title") or f"ECB Speech ({dt})").strip()
            subtitle = (row.get("subtitle") or "").strip()
            body = (row.get("contents") or "").strip()[: self.max_chars]
            text = f"{title}\nSpeaker: {speakers} | Date: {dt}" + (f"\n{subtitle}" if subtitle else "") + f"\n\n{body}"
            yield Document(
                doc_id=f"ecb_speech:{dt}:{idx}",
                year=year,
                timestamp=f"{dt}T12:00:00Z",
                source="ecb-speeches",
                domain=self.domain,
                title=title,
                text=text,
                url=f"https://www.ecb.europa.eu/press/key/date/{year}/html/ecb.sp{dt.replace('-', '')}_{idx}.en.html",
                causal_proof=f"ecb-csv:{dt}:{idx}",
                token_count=estimate_tokens(text),
                time_precision="day",
            )
