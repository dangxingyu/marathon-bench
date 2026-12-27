"""Biomedical, clinical & public health connectors: bioRxiv, medRxiv, WHO Disease Outbreak News, openFDA & ClinicalTrials.gov."""

from __future__ import annotations

from typing import Iterator

from ..schema import ANCHOR_END, BASE_ERA_START, Document, Domain, estimate_tokens
from .base import BaseConnector, PoliteHTTPClient, html_to_text


class _RxivBaseConnector(BaseConnector):
    server_name: str = "biorxiv"
    domain = Domain.SCIENCE
    causal_proof_kind = "biorxiv-version-date"
    throughput_tier = "api"
    native_precision = "day"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        yielded = 0
        # Sample clean 10-day windows across the year (bioRxiv asks for sequential polite calls)
        windows = [(f"{year}-02-01", f"{year}-02-10"), (f"{year}-08-01", f"{year}-08-10")]
        with PoliteHTTPClient(min_interval_sec=0.5, timeout=25.0) as client:
            for d_from, d_to in windows:
                if yielded >= limit:
                    break
                try:
                    resp = client.get(f"https://api.biorxiv.org/details/{self.server_name}/{d_from}/{d_to}/0")
                    items = resp.json().get("collection", [])
                except Exception:
                    continue
                for item in items:
                    if yielded >= limit:
                        break
                    doi = item.get("doi") or ""
                    ver = item.get("version") or "1"
                    date_str = str(item.get("date") or "")
                    title = " ".join((item.get("title") or "").split())
                    abstract = " ".join((item.get("abstract") or "").split())
                    if not doi or len(date_str) < 10 or int(date_str[:4]) != year or len(abstract) < 80:
                        continue
                    cat = item.get("category") or ""
                    text = f"{title}\nCategory: {cat} | Version: v{ver} ({date_str})\n\n{abstract}"
                    yield Document(
                        doc_id=f"{self.server_name}:{doi}:v{ver}",
                        year=year,
                        timestamp=f"{date_str}T00:00:00Z",
                        source=self.server_name,
                        domain=self.domain,
                        title=title,
                        text=text,
                        url=f"https://doi.org/{doi}",
                        causal_proof=f"{self.server_name}-v{ver}:{doi}:{date_str}",
                        token_count=estimate_tokens(text),
                        time_precision="day",
                    )
                    yielded += 1


class BioRxivConnector(_RxivBaseConnector):
    name = "biorxiv"
    server_name = "biorxiv"
    start_year = 2014
    end_year = ANCHOR_END
    description = "bioRxiv life-sciences preprints with versioned causal dates (2014-2026)"


class MedRxivConnector(_RxivBaseConnector):
    name = "medrxiv"
    server_name = "medrxiv"
    start_year = 2019
    end_year = ANCHOR_END
    description = "medRxiv clinical & medical preprints with versioned causal dates (2019-2026)"


class WHODiseaseOutbreakConnector(BaseConnector):
    """WHO Disease Outbreak News OData API (1996-2026, exact ISO PublicationDate)."""

    name = "who_don"
    domain = Domain.NEWS
    start_year = 1996
    end_year = ANCHOR_END
    causal_proof_kind = "who-don-publication-date"
    throughput_tier = "api"
    native_precision = "second"
    description = "WHO Disease Outbreak News official global epidemic bulletins (1996-2026)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        with PoliteHTTPClient(min_interval_sec=0.35, timeout=25.0) as client:
            # Use `PublicationDateAndTime` (true original outbreak bulletin date, NOT CMS re-import `PublicationDate`)
            resp = client.get(
                "https://www.who.int/api/news/diseaseoutbreaknews",
                params={
                    "$filter": (
                        f"PublicationDateAndTime ge {year}-01-01T00:00:00Z and "
                        f"PublicationDateAndTime le {year}-12-31T23:59:59Z"
                    ),
                    "$orderby": "PublicationDateAndTime asc",
                    "$top": min(limit * 2, 50),
                },
            )
            yielded = 0
            for item in resp.json().get("value", []):
                if yielded >= limit:
                    break
                wid = item.get("Id") or item.get("DonId")
                pub = str(item.get("PublicationDateAndTime") or item.get("PublicationDate") or "")
                title = (item.get("Title") or "").strip()
                if not wid or len(pub) < 19 or not pub[:4].isdigit() or int(pub[:4]) != year or not title:
                    continue
                parts = [
                    html_to_text(item.get(field) or "")
                    for field in ("Overview", "Description", "Response", "Assessment", "Advice", "Summary")
                ]
                body = "\n\n".join(p for p in parts if p)
                if len(body) < 80:
                    continue
                iso_ts = pub[:19] + "Z"
                text = f"WHO Disease Outbreak News ({iso_ts}): {title}\n\n{body[:15_000]}"
                yield Document(
                    doc_id=f"who_don:{wid}",
                    year=year,
                    timestamp=iso_ts,
                    source="who-don",
                    domain=self.domain,
                    title=title,
                    text=text,
                    url=f"https://www.who.int/emergencies/disease-outbreak-news/item/{item.get('UrlName', wid)}",
                    causal_proof=f"who-don:{wid}:{iso_ts}",
                    token_count=estimate_tokens(text),
                    time_precision="second",
                )
                yielded += 1


class OpenFDAConnector(BaseConnector):
    """openFDA Drug Approvals (Drugs@FDA) regulatory history (1980-2026, zero-auth)."""

    name = "openfda"
    domain = Domain.POLICY
    start_year = BASE_ERA_START
    end_year = ANCHOR_END
    causal_proof_kind = "openfda-submission-status-date"
    throughput_tier = "api"
    native_precision = "day"
    description = "US FDA Drugs@FDA regulatory drug approvals & submissions (1980-2026)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        with PoliteHTTPClient(min_interval_sec=0.35, timeout=25.0) as client:
            resp = client.get(
                "https://api.fda.gov/drug/drugsfda.json",
                params={
                    "search": f"submissions.submission_status_date:[{year}0101 TO {year}1231]",
                    "limit": min(limit, 50),
                },
            )
            yielded = 0
            for item in resp.json().get("results", []):
                if yielded >= limit:
                    break
                app_num = item.get("application_number") or ""
                sponsor = item.get("sponsor_name") or "Unknown Sponsor"
                products = item.get("products") or []
                brand = products[0].get("brand_name") if products else app_num
                subs = [
                    s for s in (item.get("submissions") or [])
                    if str(s.get("submission_status_date") or "").startswith(str(year))
                ]
                if not app_num or not subs:
                    continue
                sub = subs[0]
                sdate = str(sub.get("submission_status_date"))
                iso_date = f"{sdate[:4]}-{sdate[4:6]}-{sdate[6:8]}" if len(sdate) == 8 else f"{year}-06-15"
                stype = sub.get("submission_type") or ""
                sstatus = sub.get("submission_status") or ""
                sclass = sub.get("submission_class_code_description") or ""
                title = f"FDA {app_num} ({brand}) — {stype} {sstatus} ({iso_date})"
                text = (
                    f"{title}\nSponsor: {sponsor}\nSubmission Type: {stype} | Status: {sstatus}\n"
                    f"Classification: {sclass}\n"
                    f"Products: {', '.join(p.get('brand_name', '') for p in products[:4] if p.get('brand_name'))}"
                ).strip()
                yield Document(
                    doc_id=f"openfda:{app_num}:{sdate}",
                    year=year,
                    timestamp=f"{iso_date}T00:00:00Z",
                    source="openfda",
                    domain=self.domain,
                    title=title,
                    text=text,
                    url=f"https://www.accessdata.fda.gov/scripts/cder/daf/index.cfm?event=overview.process&ApplNo={app_num.lstrip('NDABLA')}",
                    causal_proof=f"openfda-sub:{app_num}:{sdate}",
                    token_count=estimate_tokens(text),
                    time_precision="day",
                )
                yielded += 1


class ClinicalTrialsConnector(BaseConnector):
    """ClinicalTrials.gov API v2 registered clinical studies (2000-2026, day precision)."""

    name = "clinicaltrials"
    domain = Domain.SCIENCE
    start_year = 2000
    end_year = ANCHOR_END
    causal_proof_kind = "ctgov-first-post-date"
    throughput_tier = "api"
    native_precision = "day"
    description = "ClinicalTrials.gov registered clinical trial protocols & summaries (2000-2026)"

    def fetch_year(self, year: int, limit: int = 10) -> Iterator[Document]:
        if not self.supports_year(year):
            return
        with PoliteHTTPClient(min_interval_sec=0.3, timeout=25.0) as client:
            resp = client.get(
                "https://clinicaltrials.gov/api/v2/studies",
                params={
                    "query.term": f"AREA[StudyFirstPostDate]RANGE[{year}-01-01,{year}-12-31]",
                    "pageSize": min(limit, 50),
                },
            )
            for study in resp.json().get("studies", [])[:limit]:
                proto = study.get("protocolSection", {})
                ident = proto.get("identificationModule", {})
                status = proto.get("statusModule", {})
                desc = proto.get("descriptionModule", {})
                conds = proto.get("conditionsModule", {}).get("conditions", [])

                nct = ident.get("nctId") or ""
                title = (ident.get("officialTitle") or ident.get("briefTitle") or "").strip()
                summary = (desc.get("briefSummary") or "").strip()
                post_date = str((status.get("studyFirstPostDateStruct") or {}).get("date") or "")
                if not nct or len(post_date) < 4 or not post_date[:4].isdigit() or int(post_date[:4]) != year:
                    continue
                if len(summary) < 60:
                    continue
                iso_date = post_date if len(post_date) == 10 else f"{year}-06-15"
                text = f"{nct}: {title}\nConditions: {', '.join(conds[:6])}\nPosted: {iso_date}\n\n{summary}"
                yield Document(
                    doc_id=f"ctgov:{nct}",
                    year=year,
                    timestamp=f"{iso_date}T00:00:00Z",
                    source="clinicaltrials-gov",
                    domain=self.domain,
                    title=f"{nct}: {title[:120]}",
                    text=text,
                    url=f"https://clinicaltrials.gov/study/{nct}",
                    causal_proof=f"ctgov-first-post:{nct}:{iso_date}",
                    token_count=estimate_tokens(text),
                    time_precision="day",
                )
