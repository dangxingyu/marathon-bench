"""Deep science, philosophy, math, SCOTUS oral arguments & language design connectors."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterator

from ..schema import ANCHOR_END, BASE_ERA_START, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient, html_to_text

DEFAULT_SEP_SLUGS = [
    "turing-test",
    "artificial-intelligence",
    "consciousness",
    "epistemology",
    "quantum-mechanics",
    "logic-classical",
    "game-theory",
    "scientific-realism",
    "ethics-ai",
    "bayesian-epistemology",
]


class SEPArchiveConnector(BaseConnector):
    """Stanford Encyclopedia of Philosophy frozen quarterly archives (1998-2026): longitudinal knowledge drift!"""

    name = "sep_archive"
    domain = Domain.SCIENCE
    start_year = 1998
    end_year = ANCHOR_END
    causal_proof_kind = "sep-quarterly-edition"
    throughput_tier = "api"
    native_precision = "month"
    description = "Stanford Encyclopedia of Philosophy frozen quarterly archive editions (1998-2026)"

    def __init__(self, slugs: list[str] | None = None, max_chars: int = 25_000) -> None:
        self.slugs = slugs or DEFAULT_SEP_SLUGS
        self.max_chars = max_chars

    def fetch_year(self, year: int, limit: int = 5) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        edition = f"fall{year}"
        yielded = 0
        with PoliteHTTPClient(min_interval_sec=0.4, timeout=25.0) as client:
            for slug in self.slugs:
                if yielded >= limit:
                    break
                url = f"https://plato.stanford.edu/archives/{edition}/entries/{slug}/"
                try:
                    resp = client.get(url)
                    raw_html = resp.text
                    for marker in ('id="main-text"', 'id="preamble"', 'id="aueditable"'):
                        pos = raw_html.find(marker)
                        if pos != -1:
                            tag_start = raw_html.rfind("<", 0, pos)
                            raw_html = raw_html[tag_start if tag_start != -1 else pos :]
                            break
                    for end_marker in ('id="bibliography"', 'id="academic-tools"', 'id="other-internet-resources"'):
                        epos = raw_html.find(end_marker)
                        if epos != -1 and epos > 800:
                            raw_html = raw_html[:epos]
                            break
                    text = html_to_text(raw_html)[: self.max_chars]
                except Exception:
                    continue
                if len(text) < 400:
                    continue
                title = f"SEP ({edition}): {slug.replace('-', ' ').title()}"
                yield Document(
                    doc_id=f"sep:{edition}:{slug}",
                    year=year,
                    timestamp=f"{year:04d}-11-01T00:00:00Z",
                    source="stanford-sep-archive",
                    domain=self.domain,
                    title=title,
                    text=text,
                    url=url,
                    causal_proof=f"sep-edition:{edition}:{slug}",
                    token_count=estimate_tokens(text),
                    time_precision="month",
                )
                yielded += 1


class InspireHEPConnector(BaseConnector):
    """INSPIRE-HEP high-energy physics & astrophysics literature (1980-2026, fills pre-arXiv 1980-1991!)."""

    name = "inspire_hep"
    domain = Domain.SCIENCE
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "inspire-earliest-date"
    throughput_tier = "api"
    native_precision = "day"
    description = "INSPIRE-HEP high-energy physics & pre-arXiv preprints (1980-2026, zero-auth)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        with PoliteHTTPClient(min_interval_sec=0.35, timeout=25.0) as client:
            resp = client.get(
                "https://inspirehep.net/api/literature",
                params={"q": f"de {year}", "size": min(limit * 2, 50), "fields": "titles,abstracts,earliest_date"},
            )
            yielded = 0
            for hit in resp.json().get("hits", {}).get("hits", []):
                if yielded >= limit:
                    break
                hid = hit.get("id")
                meta = hit.get("metadata", {})
                edate = str(meta.get("earliest_date") or "")
                if not hid or len(edate) < 4 or not edate[:4].isdigit() or int(edate[:4]) != year:
                    continue
                titles = meta.get("titles") or []
                abstracts = meta.get("abstracts") or []
                title = (titles[0].get("title") if titles else "") or ""
                abstract = (abstracts[0].get("value") if abstracts else "") or ""
                if not title or len(abstract) < 80:
                    continue
                iso_date = edate if len(edate) == 10 else f"{year}-06-15"
                text = f"{title}\n\n{abstract}"
                yield Document(
                    doc_id=f"inspire:{hid}",
                    year=year,
                    timestamp=f"{iso_date}T00:00:00Z",
                    source="inspire-hep",
                    domain=self.domain,
                    title=title.strip(),
                    text=text,
                    url=f"https://inspirehep.net/literature/{hid}",
                    causal_proof=f"inspire-earliest:{hid}:{edate}",
                    token_count=estimate_tokens(text),
                    time_precision="day" if len(edate) == 10 else "year",
                )
                yielded += 1


class ZbMathConnector(BaseConnector):
    """zbMATH Open mathematics literature & CC BY-SA expert reviews (1980-2026)."""

    name = "zbmath"
    domain = Domain.SCIENCE
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "zbmath-pub-year"
    throughput_tier = "api"
    native_precision = "year"
    description = "zbMATH Open mathematical literature & expert reviews (1980-2026, CC BY-SA)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        with PoliteHTTPClient(min_interval_sec=0.35, timeout=25.0) as client:
            resp = client.get(
                "https://api.zbmath.org/v1/document/_search",
                params={"search_string": f"py:{year}", "results_per_page": min(limit * 2, 40)},
            )
            yielded = 0
            for item in resp.json().get("result", []):
                if yielded >= limit:
                    break
                zid = item.get("identifier") or item.get("id")
                if str(item.get("year") or "") != str(year):
                    continue
                title = ((item.get("title") or {}).get("title") or "").strip()
                ed = item.get("editorial_contributions") or []
                review = " ".join(c.get("text", "") for c in ed if c.get("text")).strip()
                if not zid or not title or len(review) < 80:
                    continue
                text = f"{title} ({year})\n\n{review[:10_000]}"
                yield Document(
                    doc_id=f"zbmath:{zid}",
                    year=year,
                    timestamp=f"{year:04d}-06-15T00:00:00Z",
                    source="zbmath-open",
                    domain=self.domain,
                    title=title,
                    text=text,
                    url=f"https://zbmath.org/{zid}",
                    causal_proof=f"zbmath:{zid}:{year}",
                    token_count=estimate_tokens(text),
                    time_precision="year",
                )
                yielded += 1


class OyezSCOTUSConnector(BaseConnector):
    """Oyez US Supreme Court case summaries, facts, questions & rulings (1980-2026, zero-auth)."""

    name = "oyez_scotus"
    domain = Domain.LAW
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "oyez-decision-date"
    throughput_tier = "api"
    native_precision = "day"
    description = "Oyez US Supreme Court case facts, constitutional questions & conclusions (1980-2026)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        with PoliteHTTPClient(min_interval_sec=0.3, timeout=25.0) as client:
            resp = client.get("https://api.oyez.org/cases", params={"filter": f"term:{year}", "per_page": min(limit * 2, 40)})
            cases = resp.json() if isinstance(resp.json(), list) else []
            for item in cases:
                if yielded >= limit:
                    break
                href = item.get("href")
                if not href:
                    continue
                try:
                    detail = client.get(href).json()
                except Exception:
                    continue
                name = (detail.get("name") or item.get("name") or "").strip()
                facts = html_to_text(detail.get("facts_of_the_case") or "")
                question = html_to_text(detail.get("question") or "")
                conclusion = html_to_text(detail.get("conclusion") or "")
                body = "\n\n".join(x for x in (facts, f"Question: {question}" if question else "", f"Conclusion: {conclusion}" if conclusion else "") if x)
                if len(body) < 120:
                    continue
                # Use decision or argument date from timeline if available, clamped to `year`
                iso_date = f"{year:04d}-06-15"
                for ev in detail.get("timeline") or []:
                    dates = ev.get("dates") or []
                    if dates and isinstance(dates[0], (int, float)):
                        dt = datetime.fromtimestamp(dates[0], tz=timezone.utc)
                        if dt.year == year:
                            iso_date = dt.strftime("%Y-%m-%d")
                            break
                cid = detail.get("ID") or item.get("ID")
                text = f"US Supreme Court ({year} Term): {name}\n\n{body}"
                yield Document(
                    doc_id=f"oyez:{cid}",
                    year=year,
                    timestamp=f"{iso_date}T00:00:00Z",
                    source="oyez-scotus",
                    domain=self.domain,
                    title=name,
                    text=text,
                    url=href,
                    causal_proof=f"oyez-case:{cid}:{iso_date}",
                    token_count=estimate_tokens(text),
                    time_precision="day",
                )
                yielded += 1


class PythonPEPsConnector(BaseConnector):
    """Python Enhancement Proposals (PEPs) index & full rationale texts (2000-2026)."""

    name = "python_peps"
    domain = Domain.STANDARDS
    start_year = 2000
    end_year = ANCHOR_END
    causal_proof_kind = "pep-created-date"
    throughput_tier = "api"
    native_precision = "day"
    description = "Python Enhancement Proposals (PEPs) language design & rationale (2000-2026)"

    def __init__(self) -> None:
        self._peps_cache: dict[str, dict] | None = None

    def _load_peps(self, client: PoliteHTTPClient) -> dict[str, dict]:
        if self._peps_cache is None:
            self._peps_cache = client.get("https://peps.python.org/api/peps.json").json()
        return self._peps_cache

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        with PoliteHTTPClient(min_interval_sec=0.25, timeout=25.0) as client:
            peps = self._load_peps(client)
            for num, meta in peps.items():
                if yielded >= limit:
                    break
                created = str(meta.get("created") or "")
                # Format: "13-Jun-2000"
                try:
                    dt = datetime.strptime(created, "%d-%b-%Y").replace(tzinfo=timezone.utc)
                except ValueError:
                    continue
                if dt.year != year:
                    continue
                title = (meta.get("title") or f"PEP {num}").strip()
                authors = (meta.get("authors") or "").strip()
                url = meta.get("url") or f"https://peps.python.org/pep-{int(num):04d}/"
                body = ""
                try:
                    body = html_to_text(client.get(url).text)[:20_000]
                except Exception:
                    pass
                text = body if len(body) > 200 else f"PEP {num}: {title}\nAuthors: {authors}\nCreated: {dt.strftime('%Y-%m-%d')}"
                yield Document(
                    doc_id=f"pep:{int(num):04d}",
                    year=year,
                    timestamp=dt.strftime("%Y-%m-%dT00:00:00Z"),
                    source="python-peps",
                    domain=self.domain,
                    title=f"PEP {num}: {title}",
                    text=text,
                    url=url,
                    causal_proof=f"pep-created:{num}:{dt.strftime('%Y-%m-%d')}",
                    token_count=estimate_tokens(text),
                    time_precision="day",
                )
                yielded += 1
