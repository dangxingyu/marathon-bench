# Chronicle v4

Chronicle is the data behind Marathon: dated public text, ordered by the time
it became public, packed into weekly and daily periods. Version 4 is the
version used by Marathon v1.

Download: Hugging Face dataset `xingyudang/chronicle`, tag `v4` (`weekly.tar`,
`daily.tar`, `tokenizer.json`), or `python -m chronicle.hub track weekly data/`,
which checks the SHA-256 recorded in `src/chronicle/hub.py`.

## Layout

A track directory holds `manifest.json` and one directory per period. Each
period has a `train` and an `eval` split; each split is `NAME.bin` (packed
uint16 token ids, one end token after every document) and `NAME.idx.npy` (one
row per document: token offset, length, availability time, source id). The
manifest lists every split with its token count and SHA-256, the source names,
the per-period quotas and the tokenizer's SHA-256 and token byte lengths, which
is all that BPB needs. `chronicle.open(root, verify=True)` checks every hash.

| Track | Periods | Train / eval tokens per source per period |
|---|---|---|
| weekly | 40 annual base periods (1980–2019), 52 warm-up weeks (2019), 130 dev weeks from 2020-01-06, 131 test weeks from 2022-07-04 | 32,768 / 8,192 |
| daily | 44 annual base periods (1980–2023), 52 warm-up weeks (2023), 365 dev days from 2024-01-01, 366 test days from 2024-12-31 | 6,144 / 4,096 |

Warm-up weeks use the weekly quotas on both tracks. The daily warm-up eval
splits are the weekly test splits of 2023, so daily runs must never read them.

## Sources

Stream periods and the warm-up year draw a fixed share from each of six
sources. Each document carries the time its exact text became public, and it
belongs to the period containing that time.

| Source | Input | Time of a document | Terms |
|---|---|---|---|
| Hacker News | comments and stories, `open-index/hacker-news` on Hugging Face | post time (edits allowed for two hours are accepted) | text belongs to its authors; Hacker News API terms |
| CC-NEWS | Common Crawl news WARCs: two files a day, six 512 KiB ranges from each | WARC capture time | Common Crawl terms of use; articles belong to their publishers |
| Wikipedia | English Wikipedia full revision history, 2026-12-01 dump (345 of 3,449 archives, listed in `marin/inputs/`) | revision time; the text is the words that revision added | CC BY-SA 4.0 and GFDL |
| arXiv | titles and abstracts, `librarian-bots/arxiv-metadata-snapshot` | announcement of the latest version plus one day | metadata CC0 1.0 |
| Stack Exchange | posts from the 2026-03-31 dump, `flymin/stackexchange_20260331` | last edit, else creation | CC BY-SA (2.5, 3.0 or 4.0 by post date) |
| GH Archive | issues, pull requests and commit messages from one full hour a day | event time | GitHub terms; content belongs to its authors |

The base era is an annual archive of long documents that never contains the
six stream sources: US patents (Common Pile USPTO), IETF RFCs, the US Federal
Register, European Central Bank speeches and dated web pages from FineWeb
(ODC-By 1.0). The tokenizer, a 4,096-id byte-level BPE, was fitted on the base
era alone: the 1980–2000 part of the annual archive (`tokenizer.json`, SHA-256 `c11b20ff…`, equal to the manifest's `tokenizer_sha256`).

Redistributing token shards derived from these sources is done for research.
If you are a rights holder and want a source removed, open an issue.

## How the tracks were built

All steps are deterministic given the inputs. The code is in `marin/`.

1. **Clean and date** (`marathon_map.py map`). Each source is parsed into
   documents with an availability time, a group key (thread, article, page,
   ticket, paper or question) and cleaned text.
2. **Cap per day** (`marathon_map.py reduce`). For each UTC day, whole groups
   are kept in a salted hash order up to a byte cap.
3. **Deduplicate in time order** (`marathon_build.py`). One pass over all
   documents of all sources in time order: paragraphs seen in two earlier kept
   documents are stripped, and URL, exact and MinHash near-duplicates of any
   earlier kept document are dropped. A decision is final when a document
   arrives; later documents never change it.
4. **Split by group.** A group goes to eval if a hash of its key falls below
   0.4, else to train, on both tracks alike, so a thread or article never
   straddles train and eval.
5. **Fill each period.** Per period, split and source, groups are taken in
   hash order until the quota is full. One group contributes at most
   max(quota / 8, 1,024) tokens; inside a larger group, documents are sampled
   by hash, and a document that does not fit is cut at a character boundary.
   Every document is followed by one end token, which counts toward the quota.
   A source that is short in some period stays short; nothing is borrowed from
   other periods. `fill.json` reports every split's fill.

To rebuild from scratch on an Iris cluster, see `marin/README.md`. The Hugging
Face inputs are read from their `main` revisions, so a rebuild months later may
differ; the published shards and their hashes are the reference.
