# Chronicle connector reference

Complete reference for all **64 strictly causal historical connectors** registered in `chronicle.build.connectors.CONNECTOR_REGISTRY` (`1980–2026`).

Every connector emits validated `Document` records with an explicit `causal_proof` and honest `native_precision`. The temporal engine computes a conservative upper-bound `available_after_epoch` so coarse records never leak into finer-grained `snapshot_as_of` queries:

| `native_precision` | Conservative Unlock Rule (`available_after_epoch`) |
| :--- | :--- |
| `second` | Exact UTC publication / crawl / filing second |
| `minute` | End of publication minute (`:59Z`) |
| `day` | End of publication day (`23:59:59Z`) |
| `month` | End of publication month (`23:59:59Z`) |
| `year` | End of publication year (`YYYY-12-31T23:59:59Z`) |

## Coverage Summary

- **Total connectors**: 64 (`bulk`: 11, `stream`: 7, `api`: 46)
- **Domains**: `science` (15), `news` (11), `web` (9), `code` (7), `finance` (7), `forum` (5), `law` (4), `policy` (3), `standards` (2), `wiki` (1)
- **Auth**: 61 free/no-auth; 3 optional API-key sources

### Quick CLI Usage

```bash
# List all connectors live from your installed version
uv run chronicle list-connectors

# Harvest one or more connectors into year-partitioned Zstd JSONL shards
uv run chronicle harvest --connectors openalex,sec_edgar,fomc --start-year 1995 --end-year 2026 --per-year 20 --out ./data

# Import your own local Parquet / JSONL(.zst) files without writing a connector
uv run chronicle harvest --connectors local_bulk --start-year 2020 --end-year 2025 --out ./data
```

To add a source, subclass `BaseConnector` in `src/chronicle/build/connectors/base.py` and register it in `connectors/__init__.py`.

## 1. Bulk & High-Throughput Connectors (10B–50B Token Workhorses)

HTTP-Range Parquet streaming, WARC/WET/firehose archives, and local bulk importers.

| Connector | Domain | Years | Precision | Causal Proof | Auth | Description |
| :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| `gh_archive` | `code` | 2011–2026 | `second` | `gharchive-event-created-at` | Free | GH Archive hourly GitHub Issues/PRs/Commits streams (2011-2026, second-level bulk) |
| `ecb_speeches` | `finance` | 1997–2026 | `day` | `ecb-speech-date` | Free | European Central Bank full-text policy speeches CSV (1997-2026, zero-auth bulk) |
| `gdelt_15m` | `news` | 2015–2026 | `minute` | `gdelt-v2-15m-bucket` | Free | GDELT 2.0 true 15-minute global news & event buckets (2015-2026) |
| `cc_news` | `news` | 2016–2026 | `second` | `cc-news-warc-date` | Free | Common Crawl CC-NEWS global news WARC archives (2016-2026) streamed over HTTP |
| `hf_openwebmath` | `science` | 2013–2023 | `day` | `openwebmath-crawl-date` | Free | OpenWebMath (14.7B tokens math & LaTeX web corpus, 2013-2023) via HTTP Range Parquet |
| `hf_common_corpus` | `web` | 1980–2026 | `year` | `common-corpus-pub-year` | Free | PleIAs Common Corpus (2T+ public-domain books/news/gov/law) streamed via HTTP Range Parquet |
| `hf_common_pile` | `web` | 1980–2026 | `year` | `common-pile-pub-year` | Free | Common Pile v0.1 (8TB public-domain & open-license corpus) via HTTP Range Parquet |
| `local_bulk` | `web` | 1980–2026 | `second` | `local-dump-timestamp` | Free | Bring-your-own local Parquet / JSONL(.zst) historical dump importer |
| `commoncrawl` | `web` | 2008–2026 | `second` | `cc-warc-date-crawl-id` | Free | Common Crawl WET plain-text web snapshots (2008-2026) streamed directly over HTTP |
| `hf_fineweb` | `web` | 2013–2026 | `second` | `fineweb-cc-dump-date` | Free | Full 15T HuggingFaceFW/fineweb general web corpus (2013-2026) via HTTP Range Parquet |
| `hf_fineweb_edu` | `web` | 2013–2026 | `second` | `fineweb-cc-dump-date` | Free | HuggingFace FineWeb-Edu (15T pool) streamed by CC-MAIN-YYYY-WW via HTTP Range Parquet |

## 2. Streaming & Real-Time Event Connectors

Fine-grained news wires, prediction markets, social/code feeds, and 15-minute event buckets.

| Connector | Domain | Years | Precision | Causal Proof | Auth | Description |
| :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| `lore_lkml` | `code` | 1995–2026 | `second` | `lkml-message-timestamp` | Free | Linux Kernel Mailing List (lore.kernel.org) engineering discussions (1995-2026) |
| `python_dev_mail` | `code` | 1999–2023 | `second` | `hyperkitty-mbox-rfc2822-date` | Free | python-dev HyperKitty mailing list mbox archive (1999-2023, second-level design debates) |
| `ubuntu_irc` | `forum` | 2004–2026 | `minute` | `ubuntu-irclog-minute` | Free | Ubuntu #ubuntu IRC daily logs (2004-2026, minute-precision real-time chat) |
| `reddit` | `forum` | 2005–2026 | `second` | `reddit-created-utc` | Free | Historical Reddit posts across tech/science/worldnews/econ (2005-2026) via Arctic Shift |
| `caselaw` | `law` | 1980–2020 | `day` | `cap-decision-date` | Free | Harvard Caselaw Access Project US Supreme Court opinions (1980-2020, zero-auth) |
| `ia_magazines` | `news` | 1980–2005 | `month` | `ia-magazine-cover-date` | Free | Internet Archive historical computer magazines OCR full text (BYTE, Dr. Dobb's, 1980-2005) |
| `pmc_fulltext` | `science` | 1980–2026 | `year` | `pmc-open-access-pub-year` | Free | PubMed Central Open Access full-text scientific papers (1980-2026) via BioC JSON |

## 3. Historical API & Domain Archive Connectors

Point-in-time scientific, legal, macro-policy, financial, standards, and early-web archives.

| Connector | Domain | Years | Precision | Causal Proof | Auth | Description |
| :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| `nvd_cve` | `code` | 1988–2026 | `second` | `nvd-cve-published-ts` | Free | NIST National Vulnerability Database CVE advisories (1988-2026, second-level) |
| `pypi_releases` | `code` | 2003–2026 | `second` | `pypi-upload-time-iso` | Free | PyPI historical Python/ML package releases (2003-2026, exact upload_time_iso_8601) |
| `github` | `code` | 2008–2026 | `second` | `github-commit-or-release-timestamp` | Free | GitHub historical repositories & commit-pinned docs (2008-2026, optional GITHUB_TOKEN) |
| `stackexchange` | `code` | 2008–2026 | `second` | `stackexchange-creation-date` | Free | StackOverflow / StackExchange technical Q&A (2008-2026) gated by creation_date |
| `alfred_macro` | `finance` | 1980–2026 | `day` | `alfred-vintage-date` | Free | St. Louis Fed ALFRED point-in-time macro vintages (1980-2026, zero GDP/CPI revision leakage) |
| `fomc` | `finance` | 1980–2026 | `second` | `fed-fomc-meeting-date` | Free | Federal Reserve FOMC monetary policy statements & minutes (1980-2026) |
| `worldbank` | `finance` | 1980–2026 | `day` | `worldbank-docdt` | Free | World Bank economic & country development reports (1980-2026, zero-auth) |
| `sec_edgar` | `finance` | 1994–2026 | `second` | `sec-edgar-acceptance-datetime` | Free | SEC EDGAR corporate filings (1994-2026) with exact second-level acceptanceDateTime |
| `polymarket` | `finance` | 2020–2026 | `second` | `polymarket-created-closed-ts` | Free | Polymarket prediction market questions & resolutions (2020-2026, exact Perplexity eval style) |
| `kalshi` | `finance` | 2021–2026 | `second` | `kalshi-open-time` | Free | Kalshi regulated macroeconomic & event contract specifications (2021-2026, second-level) |
| `ia_usenet` | `forum` | 1980–2005 | `year` | `internet-archive-item-year` | Free | Internet Archive historical Usenet / early computing texts (1980-2005) |
| `hackernews` | `forum` | 2006–2026 | `second` | `hn-created-at-unix` | Free | Hacker News top stories & Ask HN threads (2006-2026) filtered by creation timestamp |
| `manifold` | `forum` | 2021–2026 | `second` | `manifold-created-epoch-ms` | Free | Manifold Markets science, tech & policy forecasting questions (2021-2026, second-level) |
| `courtlistener` | `law` | 1980–2026 | `second` | `courtlistener-date-filed` | `COURTLISTENER_API_KEY` | FreeLaw CourtListener federal & state opinions (1980-2026, free COURTLISTENER_API_KEY) |
| `oyez_scotus` | `law` | 1980–2026 | `day` | `oyez-decision-date` | Free | Oyez US Supreme Court case facts, constitutional questions & conclusions (1980-2026) |
| `uk_legislation` | `law` | 1980–2026 | `day` | `ukpga-enactment-year` | Free | UK Legislation Acts of Parliament statutes & summaries (1980-2026, zero-auth) |
| `nyt_archive` | `news` | 1980–2026 | `second` | `nyt-archive-pub-date` | `NYT_API_KEY` | New York Times Archive headlines & lead paragraphs (1980-2026, free NYT_API_KEY) |
| `tidbits` | `news` | 1990–2026 | `second` | `wp-date-gmt` | Free | TidBITS 36-year computing & early-web journalism archive (1990-2026, WP REST) |
| `who_don` | `news` | 1996–2026 | `second` | `who-don-publication-date` | Free | WHO Disease Outbreak News official global epidemic bulletins (1996-2026) |
| `guardian` | `news` | 1999–2026 | `second` | `guardian-web-publication-date` | `GUARDIAN_API_KEY` | The Guardian full-text historical journalism (1999-2026, free GUARDIAN_API_KEY) |
| `wikinews` | `news` | 2004–2026 | `second` | `wikinews-revision-timestamp` | Free | English Wikinews open-license historical news articles (2004-2026) |
| `global_voices` | `news` | 2005–2026 | `second` | `wp-date-gmt` | Free | Global Voices CC-BY international citizen journalism (2005-2026, WP REST) |
| `gdelt_tv` | `news` | 2009–2026 | `second` | `gdelt-tv-clip-date` | Free | GDELT TV API 2.0 broadcast news captions (CNN/BBC/CSPAN, 2009-2026, second-level) |
| `gdelt` | `news` | 2017–2026 | `second` | `gdelt-seendate` | Free | GDELT global news articles (2017-2026) gated by exact crawl seendate |
| `hansard` | `policy` | 1980–2026 | `day` | `hansard-sitting-date` | Free | UK Parliament Hansard verbatim legislative & economic debates (1980-2026) |
| `openfda` | `policy` | 1980–2026 | `day` | `openfda-submission-status-date` | Free | US FDA Drugs@FDA regulatory drug approvals & submissions (1980-2026) |
| `federal_register` | `policy` | 1994–2026 | `day` | `federal-register-publication-date` | Free | US Federal Register rules, notices & executive orders (1994-2026) |
| `crossref` | `science` | 1980–2026 | `day` | `crossref-doi-pub-date` | Free | Crossref global scholarly abstracts across engineering, econ, law & science (1980-2026) |
| `datacite` | `science` | 1980–2026 | `year` | `datacite-doi-pub-year` | Free | DataCite global research datasets & software DOI descriptions (1980-2026) |
| `inspire_hep` | `science` | 1980–2026 | `day` | `inspire-earliest-date` | Free | INSPIRE-HEP high-energy physics & pre-arXiv preprints (1980-2026, zero-auth) |
| `nasa_ntrs` | `science` | 1980–2026 | `day` | `nasa-ntrs-pub-date` | Free | NASA Technical Reports Server aerospace & space science reports (1980-2026) |
| `openalex` | `science` | 1980–2026 | `day` | `openalex-publication-year` | Free | OpenAlex scholarly works across CS, Econ, Law, Physics, Medicine (1980-2026) |
| `pubmed` | `science` | 1980–2026 | `year` | `pubmed-publication-year` | Free | NCBI PubMed scientific abstracts spanning the entire 1980-2026 range |
| `usgs_earthquakes` | `science` | 1980–2026 | `second` | `usgs-event-epoch-ms` | Free | USGS global major earthquake catalog (1980-2026, exact UTC second precision) |
| `zbmath` | `science` | 1980–2026 | `year` | `zbmath-pub-year` | Free | zbMATH Open mathematical literature & expert reviews (1980-2026, CC BY-SA) |
| `arxiv` | `science` | 1991–2026 | `second` | `arxiv-v1-submitted-date` | Free | arXiv scientific preprints (1991-2026) strictly gated by original submission date |
| `sep_archive` | `science` | 1998–2026 | `month` | `sep-quarterly-edition` | Free | Stanford Encyclopedia of Philosophy frozen quarterly archive editions (1998-2026) |
| `clinicaltrials` | `science` | 2000–2026 | `day` | `ctgov-first-post-date` | Free | ClinicalTrials.gov registered clinical trial protocols & summaries (2000-2026) |
| `biorxiv` | `science` | 2014–2026 | `day` | `biorxiv-version-date` | Free | bioRxiv life-sciences preprints with versioned causal dates (2014-2026) |
| `medrxiv` | `science` | 2019–2026 | `day` | `biorxiv-version-date` | Free | medRxiv clinical & medical preprints with versioned causal dates (2019-2026) |
| `rfc` | `standards` | 1980–2026 | `month` | `rfc-publication-date` | Free | IETF RFC internet standards (1980-2026), abstracts or full plain-text RFCs |
| `python_peps` | `standards` | 2000–2026 | `day` | `pep-created-date` | Free | Python Enhancement Proposals (PEPs) language design & rationale (2000-2026) |
| `demo` | `web` | 1980–2026 | `second` | `demo-deterministic` | Free | Offline deterministic historical + synthetic corpus (1980-2026) for testing |
| `openlibrary` | `web` | 1980–2026 | `year` | `openlibrary-first-publish-year` | Free | Open Library books, subjects & opening sentences (1980-2026, zero-auth) |
| `wayback` | `web` | 1996–2026 | `second` | `wayback-cdx-capture-timestamp` | Free | Internet Archive Wayback Machine raw HTML snapshots (1996-2026) via CDX + id_ replay |
| `wikipedia` | `wiki` | 2001–2026 | `second` | `wikipedia-revid-timestamp` | Free | English Wikipedia exact historical revisions (2001-2026) as of Dec 31 of each year |

## Per-Connector Notes & Environment Variables

Optional API keys (only needed if you explicitly enable those connectors):

- **`courtlistener`**: set `COURTLISTENER_API_KEY` (`1980–2026`, `law`).
- **`guardian`**: set `GUARDIAN_API_KEY` (`1999–2026`, `news`).
- **`nyt_archive`**: set `NYT_API_KEY` (`1980–2026`, `news`).

All other connectors run without API keys (setting `GITHUB_TOKEN` optionally raises rate limits for `github`, and `SEC_USER_AGENT` customizes the SEC EDGAR User-Agent header).
