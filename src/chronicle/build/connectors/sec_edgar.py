"""SEC EDGAR connector (1994-2026): corporate 10-K / 8-K / 10-Q filings with exact second-level acceptanceDateTime."""

from __future__ import annotations

import os
import re
from typing import Iterator

from ..schema import ANCHOR_END, Document, Domain, estimate_tokens
from ..temporal import TimePrecision
from .base import BaseConnector, PoliteHTTPClient, html_to_text

_IXBRL_HEADER_RE = re.compile(r"<ix:header\b[^>]*>.*?</ix:header>", re.IGNORECASE | re.DOTALL)
_IXBRL_META_RE = re.compile(
    r"<ix:(?:hidden|references|resources)\b[^>]*>.*?</ix:(?:hidden|references|resources)>",
    re.IGNORECASE | re.DOTALL,
)

# SEC EDGAR fair-access policy requires `<AppName> <contact@domain>` format (no URLs)
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "Chronicle-builder contact@example.com")  # set to your own name and email

# Major long-lived public companies with filings spanning 1994-2026
DEFAULT_CIKS: dict[str, str] = {
    "0000320193": "Apple Inc.",
    "0000789019": "Microsoft Corp.",
    "0000051143": "IBM Corp.",
    "0000050863": "Intel Corp.",
    "0001018724": "Amazon.com Inc.",
}


class SECEdgarConnector(BaseConnector):
    name = "sec_edgar"
    domain = Domain.FINANCE
    start_year = 1994
    end_year = ANCHOR_END
    causal_proof_kind = "sec-edgar-acceptance-datetime"
    native_precision = "second"
    description = "SEC EDGAR corporate filings (1994-2026) with exact second-level acceptanceDateTime"

    def __init__(
        self,
        ciks: dict[str, str] | None = None,
        forms: set[str] | None = None,
        fetch_body: bool = False,
        max_chars: int = 25_000,
        timeout: float = 20.0,
    ) -> None:
        self.ciks = ciks or DEFAULT_CIKS
        self.forms = forms or {"10-K", "10-Q", "8-K"}
        self.fetch_body = fetch_body
        self.max_chars = max_chars
        self.timeout = timeout
        self._submissions_cache: dict[str, dict] = {}
        self._hist_file_cache: dict[str, dict] = {}

    def _get_submissions(self, client: PoliteHTTPClient, cik: str) -> dict:
        if cik not in self._submissions_cache:
            url = f"https://data.sec.gov/submissions/CIK{cik}.json"
            self._submissions_cache[cik] = client.get(url).json()
        return self._submissions_cache[cik]

    def _iter_blocks_for_year(self, client: PoliteHTTPClient, cik: str, year: int) -> Iterator[dict]:
        """Yield both `recent` and any historical submission JSON files overlapping `year` (1994-2026)."""
        data = self._get_submissions(client, cik)
        filings = data.get("filings", {})
        recent = filings.get("recent")
        if recent:
            yield recent
        for meta in filings.get("files", []):
            f_from = str(meta.get("filingFrom") or "")
            f_to = str(meta.get("filingTo") or "")
            fname = meta.get("name")
            if not fname or len(f_from) < 4 or len(f_to) < 4:
                continue
            if int(f_from[:4]) <= year <= int(f_to[:4]):
                if fname not in self._hist_file_cache:
                    try:
                        self._hist_file_cache[fname] = client.get(
                            f"https://data.sec.gov/submissions/{fname}"
                        ).json()
                    except Exception:
                        continue
                yield self._hist_file_cache[fname]

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        with PoliteHTTPClient(min_interval_sec=0.25, timeout=self.timeout, user_agent=SEC_USER_AGENT) as client:
            for cik, company_name in self.ciks.items():
                if yielded >= limit:
                    break
                try:
                    blocks = list(self._iter_blocks_for_year(client, cik, year))
                except Exception:
                    continue

                for block in blocks:
                    forms = block.get("form", [])
                    dates = block.get("filingDate", [])
                    accept_dts = block.get("acceptanceDateTime", [""] * len(forms))
                    accessions = block.get("accessionNumber", [])
                    primary_docs = block.get("primaryDocument", [])
                    descriptions = block.get("primaryDocDescription", [])

                    for form, fdate, acc_dt, acc, pdoc, desc in zip(
                        forms, dates, accept_dts, accessions, primary_docs, descriptions
                    ):
                        if yielded >= limit:
                            break
                        if form not in self.forms or not fdate or not fdate[:4].isdigit() or int(fdate[:4]) != year:
                            continue
                        acc_clean = acc.replace("-", "")
                        cik_int = str(int(cik))
                        doc_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_clean}/{pdoc}"
                        if acc_dt and len(acc_dt) >= 19 and acc_dt[:4].isdigit() and int(acc_dt[:4]) == year:
                            iso_ts = acc_dt[:19] + "Z"
                            prec: TimePrecision = "second"
                        else:
                            iso_ts = f"{fdate}T00:00:00Z"
                            prec = "day"
                        title = f"{company_name} Form {form} ({fdate})"
                        text = f"{title}. Filed & accepted at {iso_ts}. Accession {acc}. Description: {desc or form}."
                        if self.fetch_body and pdoc:
                            try:
                                raw = client.get(doc_url).text
                                # Strip inline XBRL header/hidden taxonomy blocks so real prose comes first
                                raw = _IXBRL_HEADER_RE.sub(" ", raw)
                                raw = _IXBRL_META_RE.sub(" ", raw)
                                cleaned = html_to_text(raw[:2_000_000])[: self.max_chars]
                                if len(cleaned) > 200:
                                    text = f"{title}\n\n{cleaned}"
                            except Exception:
                                pass
                        yield Document(
                            doc_id=f"sec:{cik}:{acc}",
                            year=year,
                            timestamp=iso_ts,
                            source="sec-edgar",
                            domain=self.domain,
                            title=title,
                            text=text,
                            url=doc_url,
                            causal_proof=f"sec-acceptance:{acc}:{iso_ts}",
                            token_count=estimate_tokens(text),
                            time_precision=prec,
                        )
                        yielded += 1
