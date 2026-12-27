"""Linux Kernel Mailing List (lore.kernel.org) connector (1995-2026): exact second-level systems engineering threads."""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from typing import Iterator

from ..schema import ANCHOR_END, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient, html_to_text

LKML_LORE_URL = "https://lore.kernel.org/lkml/"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


class LKMLConnector(BaseConnector):
    """Fetches historical Linux Kernel Mailing List messages from lore.kernel.org Atom search (1995-2026)."""

    name = "lore_lkml"
    domain = Domain.CODE
    start_year = 1995
    end_year = ANCHOR_END
    causal_proof_kind = "lkml-message-timestamp"
    throughput_tier = "stream"
    native_precision = "second"
    description = "Linux Kernel Mailing List (lore.kernel.org) engineering discussions (1995-2026)"

    def __init__(self, max_chars: int = 12_000) -> None:
        self.max_chars = max_chars

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        # Query a 10-day mid-year window for fast, bounded Atom responses
        with PoliteHTTPClient(min_interval_sec=0.4, timeout=25.0) as client:
            for window in (f"{year}0301..{year}0310", f"{year}0901..{year}0910"):
                if yielded >= limit:
                    break
                try:
                    resp = client.get(LKML_LORE_URL, params={"q": f"d:{window}", "x": "A"})
                    root = ET.fromstring(resp.content)
                except Exception:
                    continue

                for entry in root.findall("atom:entry", ATOM_NS):
                    if yielded >= limit:
                        break
                    title = (entry.findtext("atom:title", default="", namespaces=ATOM_NS) or "").strip()
                    updated = (entry.findtext("atom:updated", default="", namespaces=ATOM_NS) or "").strip()
                    link_el = entry.find("atom:link", ATOM_NS)
                    url = link_el.attrib.get("href", "") if link_el is not None else ""
                    content_el = entry.find("atom:content", ATOM_NS)
                    raw_content = "".join(content_el.itertext()) if content_el is not None else ""
                    body = html_to_text(raw_content)[: self.max_chars]

                    if len(updated) < 4 or not updated[:4].isdigit() or int(updated[:4]) != year:
                        continue
                    if not title or len(body) < 80:
                        continue
                    author = (entry.findtext("atom:author/atom:name", default="", namespaces=ATOM_NS) or "").strip()
                    text = f"LKML: {title}\nFrom: {author} | Date: {updated}\n\n{body}"
                    mid = hashlib.sha1(f"{url}:{updated}:{title}".encode()).hexdigest()[:16]
                    yield Document(
                        doc_id=f"lkml:{year}:{mid}",
                        year=year,
                        timestamp=updated if updated.endswith("Z") else f"{updated[:19]}Z",
                        source="lore-lkml",
                        domain=self.domain,
                        title=title,
                        text=text,
                        url=url,
                        causal_proof=f"lkml-atom:{mid}:{updated}",
                        token_count=estimate_tokens(text),
                        time_precision="second",
                    )
                    yielded += 1
