"""IETF RFC connector (1980-2026): technical internet standards with exact publication dates."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Iterator

from ..schema import ANCHOR_END, BASE_ERA_START, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient

RFC_INDEX_XML_URL = "https://www.rfc-editor.org/rfc-index.xml"
RFC_NS = {"rfc": "https://www.rfc-editor.org/rfc-index"}
MONTH_MAP = {
    "January": "01", "February": "02", "March": "03", "April": "04",
    "May": "05", "June": "06", "July": "07", "August": "08",
    "September": "09", "October": "10", "November": "11", "December": "12",
}


class RFCConnector(BaseConnector):
    name = "rfc"
    domain = Domain.STANDARDS
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "rfc-publication-date"
    native_precision = "month"
    description = "IETF RFC internet standards (1980-2026), abstracts or full plain-text RFCs"

    def __init__(self, fetch_full_text: bool = False, max_chars: int = 40_000) -> None:
        self.fetch_full_text = fetch_full_text
        self.max_chars = max_chars
        self._by_year_cache: dict[int, list[dict[str, str]]] | None = None

    def _load_index(self, client: PoliteHTTPClient) -> dict[int, list[dict[str, str]]]:
        if self._by_year_cache is not None:
            return self._by_year_cache
        resp = client.get(RFC_INDEX_XML_URL)
        root = ET.fromstring(resp.content)
        by_year: dict[int, list[dict[str, str]]] = {}

        for entry in root.findall("rfc:rfc-entry", RFC_NS):
            doc_id_el = entry.find("rfc:doc-id", RFC_NS)
            title_el = entry.find("rfc:title", RFC_NS)
            date_el = entry.find("rfc:date", RFC_NS)
            abstract_el = entry.find("rfc:abstract", RFC_NS)
            if doc_id_el is None or date_el is None:
                continue
            year_el = date_el.find("rfc:year", RFC_NS)
            if year_el is None or not year_el.text:
                continue
            year = int(year_el.text.strip())
            if year < self.start_year or year > self.end_year:
                continue

            month_el = date_el.find("rfc:month", RFC_NS)
            month = MONTH_MAP.get((month_el.text or "").strip(), "01") if month_el is not None else "01"
            rfc_id = (doc_id_el.text or "").strip()
            title = " ".join((title_el.text or rfc_id).split()) if title_el is not None else rfc_id

            paragraphs = []
            if abstract_el is not None:
                for p in abstract_el.findall("rfc:p", RFC_NS):
                    if p.text:
                        paragraphs.append(" ".join(p.text.split()))
            abstract = "\n\n".join(paragraphs)
            num = re.sub(r"\D+", "", rfc_id)
            url = f"https://www.rfc-editor.org/rfc/rfc{int(num)}.txt" if num else ""

            by_year.setdefault(year, []).append(
                {
                    "rfc_id": rfc_id,
                    "month": month,
                    "title": title,
                    "abstract": abstract,
                    "url": url,
                }
            )
        self._by_year_cache = by_year
        return by_year

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        with PoliteHTTPClient(min_interval_sec=0.2) as client:
            entries = self._load_index(client).get(year, [])[:limit]
            for item in entries:
                rfc_id = item["rfc_id"]
                text = f"{rfc_id}: {item['title']}\n\n{item['abstract'] or item['title']}"
                if self.fetch_full_text and item["url"]:
                    try:
                        full = client.get(item["url"]).text[: self.max_chars].strip()
                        if full:
                            text = full
                    except Exception:
                        pass
                yield Document(
                    doc_id=f"rfc:{rfc_id.lower()}",
                    year=year,
                    timestamp=f"{year:04d}-{item['month']}-01T00:00:00Z",
                    source="rfc-editor",
                    domain=self.domain,
                    title=item["title"],
                    text=text,
                    url=item["url"],
                    causal_proof=f"rfc-pub:{rfc_id}:{year}-{item['month']}",
                    token_count=estimate_tokens(text),
                )
