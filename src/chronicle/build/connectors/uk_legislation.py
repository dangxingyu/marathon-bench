"""UK Legislation (legislation.gov.uk) connector (1980-2026): official UK Acts of Parliament statutes."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Iterator

from ..schema import ANCHOR_END, BASE_ERA_START, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "ukm": "http://www.legislation.gov.uk/namespaces/metadata"}


class UKLegislationConnector(BaseConnector):
    """Fetches official UK Public General Acts of Parliament from legislation.gov.uk (1980-2026, zero-auth)."""

    name = "uk_legislation"
    domain = Domain.LAW
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "ukpga-enactment-year"
    throughput_tier = "api"
    native_precision = "day"
    description = "UK Legislation Acts of Parliament statutes & summaries (1980-2026, zero-auth)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        url = f"https://www.legislation.gov.uk/ukpga/{year}/data.feed"
        yielded = 0
        with PoliteHTTPClient(min_interval_sec=0.3, timeout=25.0) as client:
            resp = client.get(url)
            root = ET.fromstring(resp.content)
            for entry in root.findall("atom:entry", ATOM_NS):
                if yielded >= limit:
                    break
                title = (entry.findtext("atom:title", default="", namespaces=ATOM_NS) or "").strip()
                summary = (entry.findtext("atom:summary", default="", namespaces=ATOM_NS) or "").strip()
                eid = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip()
                if not title or not eid:
                    continue
                slug = eid.rstrip("/").rsplit("/", 1)[-1]
                text = f"UK Act of Parliament ({year}): {title}\n\n{summary}" if summary else (
                    f"UK Public General Act enacted in {year}: {title} (Chapter {slug})."
                )
                if len(text) < 40:
                    continue
                yield Document(
                    doc_id=f"ukpga:{year}:{slug}",
                    year=year,
                    timestamp=f"{year:04d}-06-15T00:00:00Z",
                    source="uk-legislation",
                    domain=self.domain,
                    title=title,
                    text=text,
                    url=eid,
                    causal_proof=f"ukpga:{year}:c.{slug}",
                    token_count=estimate_tokens(text),
                    time_precision="year",
                )
                yielded += 1
