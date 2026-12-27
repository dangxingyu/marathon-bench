"""GitHub Historical Releases & Repos connector (2008-2026): strictly gated by creation/commit date."""

from __future__ import annotations

import os
from typing import Iterator

from ..schema import ANCHOR_END, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient

GITHUB_SEARCH_REPOS = "https://api.github.com/search/repositories"


class GitHubConnector(BaseConnector):
    name = "github"
    domain = Domain.CODE
    start_year = 2008
    end_year = ANCHOR_END
    causal_proof_kind = "github-commit-or-release-timestamp"
    description = "GitHub historical repositories & commit-pinned docs (2008-2026, optional GITHUB_TOKEN)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        headers = {"Accept": "application/vnd.github+json"}
        token = os.environ.get("GITHUB_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"

        yielded = 0
        with PoliteHTTPClient(min_interval_sec=1.0) as client:
            resp = client.get(
                GITHUB_SEARCH_REPOS,
                params={
                    "q": f"created:{year}-01-01..{year}-12-31 stars:>50",
                    "sort": "stars",
                    "order": "desc",
                    "per_page": min(limit, 30),
                },
                headers=headers,
            )
            repos = resp.json().get("items", [])
            for repo in repos:
                if yielded >= limit:
                    break
                full_name = repo.get("full_name")
                created_at = repo.get("created_at", "")
                if not full_name or len(created_at) < 4 or int(created_at[:4]) != year:
                    continue

                # Fetch the latest commit ON OR BEFORE Dec 31 of `year` so commit message/metadata is causally pure
                commit_msg = ""
                commit_sha = ""
                commit_date = created_at
                try:
                    c_resp = client.get(
                        f"https://api.github.com/repos/{full_name}/commits",
                        params={"until": f"{year}-12-31T23:59:59Z", "per_page": 1},
                        headers=headers,
                    )
                    commits = c_resp.json()
                    if isinstance(commits, list) and commits:
                        commit_sha = commits[0].get("sha", "")[:12]
                        c_info = commits[0].get("commit", {})
                        commit_msg = (c_info.get("message") or "").strip()
                        c_dt = c_info.get("committer", {}).get("date") or created_at
                        if len(c_dt) >= 4 and int(c_dt[:4]) == year:
                            commit_date = c_dt
                except Exception:
                    pass

                desc = (repo.get("description") or "").strip()
                lang = repo.get("language") or "unknown"
                text = (
                    f"Repository: {full_name} (Language: {lang}, Created: {created_at})\n"
                    f"Description: {desc}\n"
                    + (f"\nHistorical commit ({commit_sha}, {commit_date}):\n{commit_msg}" if commit_msg else "")
                ).strip()
                if len(text) < 40:
                    continue

                yield Document(
                    doc_id=f"github:{full_name}:{year}",
                    year=year,
                    timestamp=commit_date,
                    source="github",
                    domain=self.domain,
                    title=f"{full_name} ({year})",
                    text=text,
                    url=repo.get("html_url") or f"https://github.com/{full_name}",
                    causal_proof=f"github-created:{full_name}:{commit_sha or created_at}",
                    token_count=estimate_tokens(text),
                )
                yielded += 1
