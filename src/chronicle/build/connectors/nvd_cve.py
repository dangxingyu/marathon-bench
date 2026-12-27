"""NIST National Vulnerability Database (NVD CVE 2.0) connector (1988-2026): millisecond cybersecurity history."""

from __future__ import annotations

from typing import Iterator

from ..schema import ANCHOR_END, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient

NVD_CVE_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"


class NVDCVEConnector(BaseConnector):
    """Fetches official NIST NVD CVE cybersecurity advisories with exact publication timestamps (1988-2026)."""

    name = "nvd_cve"
    domain = Domain.CODE
    start_year = 1988
    end_year = ANCHOR_END
    causal_proof_kind = "nvd-cve-published-ts"
    throughput_tier = "api"
    native_precision = "second"
    description = "NIST National Vulnerability Database CVE advisories (1988-2026, second-level)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        # NVD 2.0 caps a single query window to <=120 days; sample Q1 + Q3 windows cleanly
        windows = [
            (f"{year}-01-01T00:00:00.000", f"{year}-04-20T23:59:59.999"),
            (f"{year}-07-01T00:00:00.000", f"{year}-10-20T23:59:59.999"),
        ]
        yielded = 0
        with PoliteHTTPClient(min_interval_sec=0.8, timeout=25.0) as client:
            for start_dt, end_dt in windows:
                if yielded >= limit:
                    break
                try:
                    resp = client.get(
                        NVD_CVE_URL,
                        params={
                            "pubStartDate": start_dt,
                            "pubEndDate": end_dt,
                            "resultsPerPage": min(limit - yielded + 5, 50),
                        },
                    )
                    vulns = resp.json().get("vulnerabilities", [])
                except Exception:
                    continue

                for item in vulns:
                    if yielded >= limit:
                        break
                    cve = item.get("cve", {})
                    cve_id = cve.get("id", "")
                    pub = cve.get("published", "")
                    if not cve_id or len(pub) < 19 or int(pub[:4]) != year:
                        continue
                    descs = [d.get("value", "") for d in cve.get("descriptions", []) if d.get("lang") == "en"]
                    desc = " ".join(descs).strip()
                    if len(desc) < 50:
                        continue
                    iso_ts = pub[:19] + "Z"
                    title = f"{cve_id} ({iso_ts[:10]})"
                    text = f"{cve_id} — Published {iso_ts}\n\n{desc}"
                    yield Document(
                        doc_id=f"cve:{cve_id.lower()}",
                        year=year,
                        timestamp=iso_ts,
                        source="nist-nvd",
                        domain=self.domain,
                        title=title,
                        text=text,
                        url=f"https://nvd.nist.gov/vuln/detail/{cve_id}",
                        causal_proof=f"nvd-published:{cve_id}:{iso_ts}",
                        token_count=estimate_tokens(text),
                        time_precision="second",
                    )
                    yielded += 1
