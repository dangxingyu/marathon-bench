"""Pluggable connector registry for Chronicle (63 real historical sources + demo, 1980-2026)."""

from __future__ import annotations

from .arxiv import ArxivConnector
from .base import (
    BaseConnector,
    CheckpointStore,
    PoliteHTTPClient,
    html_to_text,
    iter_raw_for_year,
    read_raw_jsonl,
    write_raw_jsonl,
)
from .biomed_health import (
    BioRxivConnector,
    ClinicalTrialsConnector,
    MedRxivConnector,
    OpenFDAConnector,
    WHODiseaseOutbreakConnector,
)
from .bulk_and_lists import (
    GHArchiveConnector,
    HFFineWebConnector,
    HFOpenWebMathConnector,
    PythonDevMailConnector,
    UbuntuIRCConnector,
)
from .caselaw import CaselawConnector
from .cc_news import CommonCrawlNewsConnector
from .commoncrawl import CommonCrawlWETConnector
from .crossref import CrossrefConnector
from .deep_science import (
    InspireHEPConnector,
    OyezSCOTUSConnector,
    PythonPEPsConnector,
    SEPArchiveConnector,
    ZbMathConnector,
)
from .demo import DemoConnector, generate_demo_corpus
from .extra_sources import (
    DataCiteConnector,
    HFCommonPileConnector,
    OpenLibraryConnector,
    PyPIReleasesConnector,
    USGSEarthquakesConnector,
)
from .federal_register import FederalRegisterConnector
from .fomc import FOMCConnector
from .forecasting import (
    ALFREDMacroConnector,
    ECBSpeechesConnector,
    KalshiConnector,
    ManifoldConnector,
    PolymarketConnector,
)
from .gdelt import GDELTNewsConnector
from .gdelt_15m import GDELT15MinConnector
from .github import GitHubConnector
from .hackernews import HackerNewsConnector
from .hansard import HansardConnector
from .hf_parquet import HFCommonCorpusConnector, HFFineWebEduConnector
from .journalism_ext import (
    GDELTTVConnector,
    GlobalVoicesConnector,
    IAMagazinesConnector,
    TidBITSConnector,
)
from .lkml import LKMLConnector
from .local_bulk import LocalBulkConnector
from .nasa_ntrs import NASANTRSConnector
from .news_api import CourtListenerConnector, GuardianConnector, NYTArchiveConnector
from .nvd_cve import NVDCVEConnector
from .openalex import OpenAlexConnector
from .pmc import PMCFullTextConnector
from .pubmed import PubMedConnector
from .reddit import RedditArcticConnector
from .rfc import RFCConnector
from .sec_edgar import SECEdgarConnector
from .stackexchange import StackExchangeConnector
from .uk_legislation import UKLegislationConnector
from .usenet import InternetArchiveUsenetConnector
from .wayback import WaybackConnector
from .wikinews import WikinewsConnector
from .wikipedia import WikipediaRevisionConnector
from .worldbank import WorldBankConnector

CONNECTOR_REGISTRY: dict[str, type[BaseConnector]] = {
    # --- High-Throughput Bulk / Streaming Engines (10B-50B+ token workhorses) ---
    "hf_fineweb": HFFineWebConnector,
    "hf_fineweb_edu": HFFineWebEduConnector,
    "hf_common_corpus": HFCommonCorpusConnector,
    "hf_common_pile": HFCommonPileConnector,
    "hf_openwebmath": HFOpenWebMathConnector,
    "commoncrawl": CommonCrawlWETConnector,
    "cc_news": CommonCrawlNewsConnector,
    "gh_archive": GHArchiveConnector,
    "gdelt_15m": GDELT15MinConnector,
    "ecb_speeches": ECBSpeechesConnector,
    "local_bulk": LocalBulkConnector,
    # --- 1980-2026 Full-Span Historical Archives (Zero-Auth) ---
    "rfc": RFCConnector,
    "pubmed": PubMedConnector,
    "pmc_fulltext": PMCFullTextConnector,
    "openalex": OpenAlexConnector,
    "crossref": CrossrefConnector,
    "datacite": DataCiteConnector,
    "inspire_hep": InspireHEPConnector,
    "zbmath": ZbMathConnector,
    "nasa_ntrs": NASANTRSConnector,
    "usgs_earthquakes": USGSEarthquakesConnector,
    "openlibrary": OpenLibraryConnector,
    "caselaw": CaselawConnector,
    "oyez_scotus": OyezSCOTUSConnector,
    "uk_legislation": UKLegislationConnector,
    "hansard": HansardConnector,
    "fomc": FOMCConnector,
    "alfred_macro": ALFREDMacroConnector,
    "worldbank": WorldBankConnector,
    "openfda": OpenFDAConnector,
    "ia_usenet": InternetArchiveUsenetConnector,
    "ia_magazines": IAMagazinesConnector,
    # --- 1988-2026 Security, Preprints, Standards, Journalism, Mailing Lists & Forums ---
    "nvd_cve": NVDCVEConnector,
    "tidbits": TidBITSConnector,
    "arxiv": ArxivConnector,
    "sec_edgar": SECEdgarConnector,
    "federal_register": FederalRegisterConnector,
    "lore_lkml": LKMLConnector,
    "wayback": WaybackConnector,
    "who_don": WHODiseaseOutbreakConnector,
    "sep_archive": SEPArchiveConnector,
    "python_dev_mail": PythonDevMailConnector,
    "python_peps": PythonPEPsConnector,
    "clinicaltrials": ClinicalTrialsConnector,
    "wikipedia": WikipediaRevisionConnector,
    "pypi_releases": PyPIReleasesConnector,
    "wikinews": WikinewsConnector,
    "ubuntu_irc": UbuntuIRCConnector,
    "global_voices": GlobalVoicesConnector,
    "reddit": RedditArcticConnector,
    "hackernews": HackerNewsConnector,
    "stackexchange": StackExchangeConnector,
    "github": GitHubConnector,
    "gdelt_tv": GDELTTVConnector,
    "biorxiv": BioRxivConnector,
    "gdelt": GDELTNewsConnector,
    "medrxiv": MedRxivConnector,
    # --- 2020-2026 Prediction Markets (Perplexity/Epochal Forecasting Parity) ---
    "polymarket": PolymarketConnector,
    "manifold": ManifoldConnector,
    "kalshi": KalshiConnector,
    # --- Optional-Key High-Signal Journalism & Law ---
    "guardian": GuardianConnector,
    "nyt_archive": NYTArchiveConnector,
    "courtlistener": CourtListenerConnector,
    # --- Offline Testing ---
    "demo": DemoConnector,
}

REAL_CONNECTORS = [
    name
    for name, cls in CONNECTOR_REGISTRY.items()
    if name not in ("demo", "local_bulk") and cls.requires_api_key is None
]

ALL_CONNECTORS_INCLUDING_KEYED = [
    name for name in CONNECTOR_REGISTRY if name not in ("demo", "local_bulk")
]


def get_connector(name: str) -> BaseConnector:
    cls = CONNECTOR_REGISTRY.get(name)
    if cls is None:
        valid = ", ".join(sorted(CONNECTOR_REGISTRY))
        raise KeyError(f"Unknown connector '{name}'. Available: {valid}")
    return cls()
