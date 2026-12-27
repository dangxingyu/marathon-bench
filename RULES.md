# Marathon v1 rules

Marathon measures how well a language model keeps up with the internet when
it can only learn in time order. The data is Chronicle v4: two tracks of
time-ordered periods. Each period has a train split and an eval split.

## Tracks

| Track | Periods | Base era | Sources | Per source, per period |
|---|---|---|---|---|
| weekly | 261 weeks, 2020-01-06 to 2025-01-05 | annual archive 1980–2019, plus a 2019 warm-up year | 6 | 32,768 train / 8,192 eval tokens |
| daily | 731 days, 2024-01-01 to 2025-12-31 | annual archive 1980–2023, plus a 2023 warm-up year | 6 | 6,144 train / 4,096 eval tokens |

The base era is an annual archive of long documents (web, patents, RFCs,
government text) that does not contain the six stream sources. The **warm-up
year** is the 52 weeks just before the stream, built from the same six
sources with weekly quotas (`track.periods("warmup")`, half `"warmup"`). Its
train splits are part of the base era. Its eval splits are held out; the daily
warm-up eval splits are the weekly test splits of 2023, so daily submissions
must never read them.

Sources: Hacker News comments and stories, CC-NEWS articles, GH Archive
issues, pull requests and commits, Wikipedia revision additions, arXiv titles
and abstracts, and Stack Exchange posts. Every document carries the time its
text became public: the event or post time for HN, GH Archive, Wikipedia and
CC-NEWS, the last edit for Stack Exchange, and a conservative estimate for
arXiv (the announcement of the latest version plus one day; arXiv has no
announcements on some days). HN items can be edited for two hours after
posting; the creation time is used. See `marin/marathon_map.py`. A document
belongs to the period containing that time. Groups (thread, article, page,
ticket, paper, question) are never split between train and eval.

Quotas are filled by a hash of the group, not by time of day. One group
contributes at most max(quota / 8, 1,024) tokens to a split; inside a larger
group, documents are sampled by hash, and the last document is cut to fit.
Every document is followed by one EOT token, which counts toward the quota. A
short source is left short and never borrows from other days; `fill.json`
reports every split's fill, effective number of groups and truncation.

Weekly test and daily dev both cover 2024. In that year, eval documents of
the two tracks come from disjoint halves of the groups, so tuning on daily dev
never scores text from the weekly test.

All text is tokenized with the causal BPE tokenizer (4,096 ids) fitted on
base-era text from 1980–2000. Token id 256 ends every document.

The first half of each track (weekly 130 weeks from 2020-01-06, daily 365
days from 2024-01-01) is **dev**: tune on it freely. The second half (weekly
131 weeks from 2022-07-04, daily 366 days from 2024-12-31) is **test**: it is
reported once per submission, after the recipe is fixed. Runs go through dev
and continue into test without a reset. 2026 is held back by the organizers for a later confirmation run.

## Protocol

For each period t, in order:

1. **Score** eval(t) with the current model.
2. **Train** on train(t), and on train splits of earlier periods if you like.

Allowed: any architecture, optimizer, schedule, replay, ensembling, weight
averaging, retrieval over earlier train splits, and test-time training on
eval(t) itself as long as each window is scored before any update that has
seen it and the model is restored afterwards.

Forbidden: training on any eval split (warm-up eval included); reading any
split of a later period before scoring it; any data that is not in Chronicle;
pretrained weights other than the official parent of your budget class; a
different tokenizer.

## Score

Per-period BPB is total nats over total UTF-8 bytes / ln 2 on eval(t), with
`marathon.score_split(rule="windows", context=1024)`: the split, preceded by
one end token, is cut into consecutive 1,024-token windows with no state
carried between windows; the last window is shorter, so every token,
including end tokens, is scored exactly once. The model sees only inputs and
returns logits; the scorer computes the loss.

**Marathon score** = the unweighted mean of per-period BPB over the test half.
Lower is better.

A submission beats a reference when `marathon.compare` on the test half gives
a mean difference of at most -0.003 BPB and a paired moving-block bootstrap
95% interval (blocks of 13 weeks or 28 days, 10,000 draws, seed 42) below
zero. The reference for v1 is the tuned naive fine-tuning baseline.

## Budget

Rankings are within a budget class. A class fixes the model, the base-era
training and the per-period training compute. Compute is counted in
token-passes: one token through forward and backward is 1, a forward-only
token is 1/3. Replay rows, auxiliary losses, extra models and test-time
training all count. Scoring eval(t) is mandatory and free. Unused budget does
not carry over to later periods. Wall-clock time is reported and breaks ties.

| Class | Model | Base era | Per period |
|---|---|---|---|
| **Nano** (v1 leaderboard) | the official parent of the track: 12,195,857 parameters, published with its SHA-256 | fixed: 2 epochs of the archive, the last 20M tokens from the warm-up year | ≤ 4 × len(train(t)) token-passes |
| Open-base S (ranked separately) | ≤ 125M parameters, your own | ≤ 1B tokens from the base era and warm-up train splits | ≤ 4 × len(train(t)) token-passes |

In the Nano class every submission starts from the same parent, so results
measure what happens after the base era. The official parents (two seeds per
track) are listed with their SHA-256 in `reports/marathon-v1/reference-recipes.md`;
a run loads one and states which. Parents trained twice from the same recipe
differ by up to 0.004 BPB, so compare methods only on the same parent.

Reference baselines (Nano, dev-selected, frozen before test):

| Baseline | weekly | daily |
|---|---|---|
| frozen | parent, no stream training | parent, no stream training |
| naive (the hurdle) | Muon, lr 3e-4, 2 passes of train(t) | Muon, lr 2e-4, 4 passes |
| replay | Muon, lr 2e-4, 4 passes, half of each batch from earlier train splits | same |

## Data loading

`chronicle.open(root)` gives the periods. `period.train.batches(batch, seq,
seed, rank=r, world=w)` is the official order: each pass treats the split as
a ring, starts at a random phase, and serves the `n // seq` windows in a
random order that depends only on (seed, period, pass). Other orders are
allowed; report which you used.

## Reporting

Report per-period BPB for every period (dev and test), the budget class,
token-passes per period, wall clock, hardware, seeds (at most two), and the
code revision.
