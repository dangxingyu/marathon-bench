"""High-throughput bulk & early-net stream connectors: GH Archive, Full FineWeb, OpenWebMath, Python-dev & Ubuntu IRC."""

from __future__ import annotations

import email
import email.policy
import email.utils
import gzip
import hashlib
import json
import re
import zlib
from datetime import timezone
from typing import Iterator

import httpx
import pyarrow.parquet as pq

from ..hygiene import extract_clean_title
from ..schema import ANCHOR_END, Document, Domain, estimate_tokens
from .base import DEFAULT_USER_AGENT, BaseConnector, PoliteHTTPClient
from .hf_parquet import HF_API_BASE, HF_RESOLVE_BASE, HFFineWebEduConnector, HTTPRangeFile, _hf_auth_headers


class GHArchiveConnector(BaseConnector):
    """GH Archive hourly GitHub event streams (2011-2026, 100B+ tokens, exact second precision)."""

    name = "gh_archive"
    domain = Domain.CODE
    start_year = 2011
    end_year = ANCHOR_END
    causal_proof_kind = "gharchive-event-created-at"
    throughput_tier = "bulk"
    native_precision = "second"
    description = "GH Archive hourly GitHub Issues/PRs/Commits streams (2011-2026, second-level bulk)"

    def fetch_hour(self, yyyymmdd_h: str, year: int, limit: int = 20) -> Iterator[Document]:
        """Stream a single hourly `https://data.gharchive.org/YYYY-MM-DD-H.json.gz` file."""
        url = f"https://data.gharchive.org/{yyyymmdd_h}.json.gz"
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
        buf = b""
        yielded = 0

        with httpx.Client(timeout=35.0, follow_redirects=True, headers={"User-Agent": DEFAULT_USER_AGENT}) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                for chunk in resp.iter_bytes(chunk_size=65536):
                    buf += decompressor.decompress(chunk)
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        if not line.strip():
                            continue
                        try:
                            ev = json.loads(line.decode("utf-8", errors="ignore"))
                        except Exception:
                            continue
                        etype = ev.get("type", "")
                        created = str(ev.get("created_at") or "")
                        if len(created) < 19 or int(created[:4]) != year:
                            continue
                        repo_name = (ev.get("repo") or {}).get("name") or ""
                        payload = ev.get("payload") or {}
                        title, body, html_url = "", "", ""

                        if etype == "IssuesEvent" and payload.get("issue"):
                            iss = payload["issue"]
                            title = (iss.get("title") or "").strip()
                            body = (iss.get("body") or "").strip()
                            html_url = iss.get("html_url") or ""
                        elif etype == "PullRequestEvent" and payload.get("pull_request"):
                            pr = payload["pull_request"]
                            title = (pr.get("title") or "").strip()
                            body = (pr.get("body") or "").strip()
                            html_url = pr.get("html_url") or ""
                        elif etype == "IssueCommentEvent" and payload.get("comment"):
                            iss = payload.get("issue") or {}
                            title = f"Comment on {iss.get('title', repo_name)}"
                            body = (payload["comment"].get("body") or "").strip()
                            html_url = payload["comment"].get("html_url") or ""
                        else:
                            continue

                        text = f"[{repo_name}] {title}\n\n{body}".strip()[:10_000]
                        if len(text) < 120:
                            continue
                        eid = ev.get("id") or hashlib.sha1(text[:200].encode()).hexdigest()[:16]
                        yield Document(
                            doc_id=f"gharchive:{eid}",
                            year=year,
                            timestamp=created[:19] + "Z",
                            source="gh-archive",
                            domain=self.domain,
                            title=f"[{repo_name}] {title[:120]}",
                            text=text,
                            url=html_url or f"https://github.com/{repo_name}",
                            causal_proof=f"gharchive:{yyyymmdd_h}:{eid}",
                            token_count=estimate_tokens(text),
                            time_precision="second",
                        )
                        yielded += 1
                        if yielded >= limit:
                            return

    def fetch_year(self, year: int, limit: int = 20) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        slots = [f"{year:04d}-03-15-14", f"{year:04d}-09-15-16"]
        per_slot = max(1, (limit + len(slots) - 1) // len(slots))
        yielded = 0
        for slot in slots:
            if yielded >= limit:
                break
            try:
                for doc in self.fetch_hour(slot, year=year, limit=min(per_slot, limit - yielded)):
                    yield doc
                    yielded += 1
                    if yielded >= limit:
                        return
            except Exception:
                continue


class HFFineWebConnector(HFFineWebEduConnector):
    """Full 15T HuggingFaceFW/fineweb general web corpus (news/blogs/forums, 2013-2026) via HTTP Range Parquet."""

    name = "hf_fineweb"
    domain = Domain.WEB
    start_year = 2013
    end_year = ANCHOR_END
    causal_proof_kind = "fineweb-cc-dump-date"
    throughput_tier = "bulk"
    native_precision = "second"
    description = "Full 15T HuggingFaceFW/fineweb general web corpus (2013-2026) via HTTP Range Parquet"

    def __init__(self, max_shards_per_year: int = 3) -> None:
        super().__init__(repo_id="HuggingFaceFW/fineweb", max_shards_per_year=max_shards_per_year)


class HFOpenWebMathConnector(BaseConnector):
    """OpenWebMath (14.7B tokens of mathematical web pages, 2013-2023) via HTTP Range Parquet."""

    name = "hf_openwebmath"
    domain = Domain.SCIENCE
    start_year = 2013
    end_year = 2023
    causal_proof_kind = "openwebmath-crawl-date"
    throughput_tier = "bulk"
    native_precision = "day"
    description = "OpenWebMath (14.7B tokens math & LaTeX web corpus, 2013-2023) via HTTP Range Parquet"

    def __init__(self, max_shards_to_scan: int = 2) -> None:
        self.max_shards_to_scan = max_shards_to_scan
        self._urls: list[str] | None = None

    def _get_urls(self) -> list[str]:
        if self._urls is None:
            headers = _hf_auth_headers()
            with PoliteHTTPClient(min_interval_sec=0.15) as client:
                tree = client.get(f"{HF_API_BASE}/open-web-math/open-web-math/tree/main/data", headers=headers).json()
            self._urls = [
                f"{HF_RESOLVE_BASE}/open-web-math/open-web-math/resolve/main/{f['path']}"
                for f in tree
                if f.get("path", "").endswith(".parquet")
            ]
        return self._urls

    def fetch_year(self, year: int, limit: int = 30) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        headers = _hf_auth_headers()
        yielded = 0
        for url in self._get_urls()[: self.max_shards_to_scan]:
            if yielded >= limit:
                break
            try:
                with HTTPRangeFile(url, headers=headers) as rf:
                    pf = pq.ParquetFile(rf)
                    cols = [c for c in ("url", "text", "date") if c in pf.schema.names]
                    for rg in range(min(pf.num_row_groups, 3)):
                        if yielded >= limit:
                            break
                        for row in pf.read_row_group(rg, columns=cols).to_pylist():
                            if yielded >= limit:
                                break
                            raw_date = str(row.get("date") or "")
                            m = re.search(r"(20[12]\d-\d{2}-\d{2})", raw_date)
                            if not m or int(m.group(1)[:4]) != year:
                                continue
                            text = (row.get("text") or "").strip()[:15_000]
                            if len(text) < 150:
                                continue
                            doc_url = str(row.get("url") or "")
                            did = hashlib.sha1(f"{doc_url}:{text[:120]}".encode()).hexdigest()[:16]
                            yield Document(
                                doc_id=f"owm:{year}:{did}",
                                year=year,
                                timestamp=f"{m.group(1)}T00:00:00Z",
                                source="openwebmath",
                                domain=self.domain,
                                title=extract_clean_title(text, fallback=doc_url),
                                text=text,
                                url=doc_url,
                                causal_proof=f"owm-crawl:{m.group(1)}",
                                token_count=estimate_tokens(text),
                                time_precision="day",
                            )
                            yielded += 1
            except Exception:
                continue


class PythonDevMailConnector(BaseConnector):
    """Python-dev HyperKitty Mailing List Archive (1999-2023, gzipped mbox exports, exact RFC-2822 second precision)."""

    name = "python_dev_mail"
    domain = Domain.CODE
    start_year = 1999
    end_year = 2023
    causal_proof_kind = "hyperkitty-mbox-rfc2822-date"
    throughput_tier = "stream"
    native_precision = "second"
    description = "python-dev HyperKitty mailing list mbox archive (1999-2023, second-level design debates)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        # Stream compact 7-day mbox.gz windows from HyperKitty (100x faster than per-email REST!)
        windows = [(3, 1, 7), (9, 1, 7)]
        yielded = 0
        with PoliteHTTPClient(min_interval_sec=0.4, timeout=30.0) as client:
            for month, d1, d2 in windows:
                if yielded >= limit:
                    break
                url = f"https://mail.python.org/archives/list/python-dev@python.org/export/python-dev@python.org-{year:04d}-{month:02d}.mbox.gz"
                try:
                    resp = client.get(
                        url,
                        params={
                            "start": f"{year:04d}-{month:02d}-{d1:02d}",
                            "end": f"{year:04d}-{month:02d}-{d2:02d}",
                        },
                    )
                    raw_mbox = gzip.decompress(resp.content).decode("utf-8", errors="ignore")
                except Exception:
                    continue
                # Split mbox messages cleanly on `\nFrom ` boundary
                chunks = re.split(r"(?m)^From [^\n]+\n", raw_mbox)
                for chunk in chunks:
                    if yielded >= limit:
                        break
                    chunk = chunk.strip()
                    if len(chunk) < 120:
                        continue
                    try:
                        msg = email.message_from_string(chunk, policy=email.policy.default)
                        subject = str(msg.get("Subject") or "").strip()
                        date_hdr = msg.get("Date")
                        if not subject or not date_hdr:
                            continue
                        dt = email.utils.parsedate_to_datetime(str(date_hdr))
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        dt_utc = dt.astimezone(timezone.utc)
                        if dt_utc.year != year:
                            continue
                        if msg.is_multipart():
                            raw_body = ""
                            for part in msg.walk():
                                if part.get_content_type() == "text/plain":
                                    raw_body = part.get_content()
                                    break
                        else:
                            raw_body = str(msg.get_content() or "")
                    except Exception:
                        continue
                    # Strip quoted reply lines (`^>`) to eliminate thread duplication
                    body = "\n".join(
                        ln for ln in raw_body.splitlines() if not ln.lstrip().startswith(">")
                    ).strip()
                    if len(body) < 80:
                        continue
                    iso_ts = dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
                    mid = hashlib.sha1(f"{subject}:{iso_ts}:{body[:80]}".encode()).hexdigest()[:14]
                    text = f"python-dev: {subject}\nDate: {iso_ts}\n\n{body[:10_000]}"
                    yield Document(
                        doc_id=f"pydev:{mid}",
                        year=year,
                        timestamp=iso_ts,
                        source="python-dev-mail",
                        domain=self.domain,
                        title=subject[:160],
                        text=text,
                        url="https://mail.python.org/archives/list/python-dev@python.org/",
                        causal_proof=f"hyperkitty-mbox:{mid}:{iso_ts}",
                        token_count=estimate_tokens(text),
                        time_precision="second",
                    )
                    yielded += 1


class UbuntuIRCConnector(BaseConnector):
    """Ubuntu IRC public daily chat logs (2004-2026, minute-level real-time technical dialogue)."""

    name = "ubuntu_irc"
    domain = Domain.FORUM
    start_year = 2004
    end_year = ANCHOR_END
    causal_proof_kind = "ubuntu-irclog-minute"
    throughput_tier = "stream"
    native_precision = "minute"
    description = "Ubuntu #ubuntu IRC daily logs (2004-2026, minute-precision real-time chat)"

    def fetch_year(self, year: int, limit: int = 4) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        sample_dates = [(3, 15), (6, 15), (9, 15), (11, 15)]
        yielded = 0
        with PoliteHTTPClient(min_interval_sec=0.35, timeout=20.0) as client:
            for month, day in sample_dates:
                if yielded >= limit:
                    break
                url = f"https://irclogs.ubuntu.com/{year:04d}/{month:02d}/{day:02d}/%23ubuntu.txt"
                try:
                    raw = client.get(url).text
                except Exception:
                    continue
                # Filter out join/part/system noise and keep real `[HH:MM] <nick> message` dialogue lines
                chat_lines = [
                    ln.strip()
                    for ln in raw.splitlines()
                    if ln.startswith("[") and "] <" in ln and len(ln.strip()) > 20
                ]
                if len(chat_lines) < 10:
                    continue
                chunk = "\n".join(chat_lines[:120])[:12_000]
                last_time_m = re.match(r"\[(\d{2}:\d{2})\]", chat_lines[min(len(chat_lines), 120) - 1])
                hhmm = last_time_m.group(1) if last_time_m else "23:59"
                iso_ts = f"{year:04d}-{month:02d}-{day:02d}T{hhmm}:00Z"
                title = f"#ubuntu IRC log ({year:04d}-{month:02d}-{day:02d}, through {hhmm} UTC)"
                yield Document(
                    doc_id=f"ubuntu_irc:{year:04d}{month:02d}{day:02d}",
                    year=year,
                    timestamp=iso_ts,
                    source="ubuntu-irc",
                    domain=self.domain,
                    title=title,
                    text=f"{title}\n\n{chunk}",
                    url=url,
                    causal_proof=f"irclog:{year:04d}-{month:02d}-{day:02d}:{hhmm}",
                    token_count=estimate_tokens(chunk),
                    time_precision="minute",
                )
                yielded += 1
