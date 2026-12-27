"""OpenAlex connector (1980-2026): 250M+ cross-disciplinary scholarly papers with reconstructed abstracts."""

from __future__ import annotations

from typing import Iterator

from ..schema import ANCHOR_END, BASE_ERA_START, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient

OPENALEX_WORKS_URL = "https://api.openalex.org/works"


def reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """Reconstruct plain-text abstract from OpenAlex's word->positions inverted index."""
    if not inverted_index:
        return ""
    pos_to_word: dict[int, str] = {}
    for word, positions in inverted_index.items():
        for pos in positions:
            pos_to_word[pos] = word
    if not pos_to_word:
        return ""
    return " ".join(pos_to_word[i] for i in sorted(pos_to_word))


class OpenAlexConnector(BaseConnector):
    name = "openalex"
    domain = Domain.SCIENCE
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "openalex-publication-year"
    native_precision = "day"
    description = "OpenAlex scholarly works across CS, Econ, Law, Physics, Medicine (1980-2026)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        cursor = "*"
        with PoliteHTTPClient(min_interval_sec=0.2) as client:
            while yielded < limit and cursor:
                per_page = min(50, (limit - yielded) * 2)
                resp = client.get(
                    OPENALEX_WORKS_URL,
                    params={
                        "filter": f"publication_year:{year},has_abstract:true,language:en",
                        "sort": "cited_by_count:desc",
                        "per-page": per_page,
                        "cursor": cursor,
                        "select": "id,title,publication_year,publication_date,abstract_inverted_index,primary_location,doi",
                    },
                )
                payload = resp.json()
                results = payload.get("results", [])
                if not results:
                    break
                for work in results:
                    if yielded >= limit:
                        break
                    if work.get("publication_year") != year:
                        continue
                    abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
                    if len(abstract) < 80:
                        continue
                    title = (work.get("title") or "").strip()
                    if not title:
                        continue
                    oa_id = (work.get("id") or "").rsplit("/", 1)[-1]
                    pub_date = work.get("publication_date") or f"{year:04d}-06-15"
                    url = work.get("doi") or work.get("id") or ""
                    text = f"{title}\n\n{abstract}"
                    yield Document(
                        doc_id=f"openalex:{oa_id}",
                        year=year,
                        timestamp=f"{pub_date}T00:00:00Z",
                        source="openalex",
                        domain=self.domain,
                        title=title,
                        text=text,
                        url=url,
                        causal_proof=f"openalex-pub:{oa_id}:{pub_date}",
                        token_count=estimate_tokens(text),
                    )
                    yielded += 1
                cursor = payload.get("meta", {}).get("next_cursor")
