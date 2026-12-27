# Marathon v1 reference recipes (frozen 2026-12-26, before any test-half scoring)

All recipes: nano (12,195,857 params), seq 1024, batch 32, Muon (stream matrices at 10x lr), base cosine from lr 5e-3, Chronicle v4, scavenger H100 (cw-rno2a). Selected on the dev half with seed 42 and confirmed with seed 2026. The test half has not been scored by any run.

## Parents (shared per track and seed)

| track | base tokens (2 epochs of the base era) | warm-up tokens (last part of the base run) | archive held-out BPB s42 / s2026 | warm-up held-out BPB s42 / s2026 |
|---|---|---|---|---|
| weekly | 124,969,502 | 20,000,000 (2019 six-source year) | 1.2901 / 1.2903 | 1.5564 / 1.5577 |
| daily | 148,774,286 | 20,000,000 (2023 six-source year) | 1.2730 / 1.2753 | 1.5314 / 1.5375 |

The held-out BPBs identify a parent; a rerun must reproduce them to 1e-3.

Official parent files (SHA-256; published as `xingyudang/marathon-v1-nano-parents`, added 12-26 after the test runs, same files the test runs verified with `--expect-parent`):

| parent | SHA-256 |
|---|---|
| weekly s42 | `37ff0dad4a923b25b49e1ab52ff1c1dc34453fb6a3f8aab60d7363d1d707dbd0` |
| weekly s2026 | `ac2c01720eb8ba651c3411312bc8ef64284be67eadc398bff3dbe2366a6031c3` |
| daily s42 | `51336cb24a7f941b09c1c6426c7982eeabca4d953b9b6f914e35d78034b9d987` |
| daily s2026 | `d129a312faf5c4df6ba669b206f08dbb463c980a1475ccf80d8b11e7ba0912b5` |

## Stream recipes

| baseline | weekly | daily |
|---|---|---|
| frozen | `--passes 0` | `--passes 0` |
| naive (official hurdle) | `--lr 3e-4 --passes 2` | `--lr 2e-4 --passes 4` |
| replay | `--lr 2e-4 --passes 4 --replay 0.5 --replay-kind uniform` | `--lr 2e-4 --passes 4 --replay 0.5 --replay-kind uniform` |

## Dev results (BPB, s42 / s2026)

| baseline | weekly dev (130 weeks) | daily dev (365 days) |
|---|---|---|
| frozen | 1.5835 / 1.5838 | 1.5849 / 1.5887 |
| naive | 1.5385 / 1.5384 | 1.5469 / 1.5512 |
| replay | 1.5314 / 1.5311 | 1.5438 / 1.5480 |

Paired block bootstrap (src/marathon/stats.py compare, bar 0.003), dev half:
- weekly replay vs naive: -0.0072 [-0.0107, -0.0038] s42; -0.0072 [-0.0108, -0.0039] s2026. Win.
- daily replay vs naive: -0.0031 [-0.0049, -0.0013] s42; -0.0032 [-0.0050, -0.0014] s2026. Win, at the bar.
- naive vs frozen: weekly -0.045 [-0.057, -0.034]; daily -0.038 [-0.045, -0.032].

## Search disclosed

Weekly (s42 unless noted): parent calibration (cold archive-only vs warm parent, 2 seeds x naive/frozen/freeze-at-52 at lr 1.2e-3); Muon lr {1e-5, 3e-5, 1e-4, 2e-4, 3e-4, 6e-4, 1.2e-3} x 4 passes, {1e-4, 2e-4, 3e-4} x 2 passes, {1e-4, 3e-4} x 1 pass; stream wd 0 at 1.2e-3 and 1e-4; AdamW stream {3e-5, 1e-4, 3e-4} x 4; EMA half-life {1, 4, 13} weeks; replay uniform {25, 50, 75}% and recent {25, 50}% at 1e-4 x 4, uniform {25, 50, 75}% at 2e-4 x 4, 50% at 3e-4 x 4 and 3e-4 x 2; freshness controls at 3e-4 x 2 (lag 1, lag 13, history only, freeze after 52) and history only at 1e-4 x 4; s2026 confirmations of 1e-4 x4, 2e-4 x4, 3e-4 x2, replay 50% at 1e-4 and 2e-4.
Daily (s42 unless noted): frozen x2 seeds; Muon lr {1e-4, 2e-4, 3e-4, 6e-4} x 4, 3e-4 x 2; replay uniform 50% at {2e-4, 3e-4} x 4, 25% at 2e-4 x 4; s2026 confirmations of naive and replay 50% at 2e-4 x 4.
Every selection run above wrote a receipt; the project's working log (12-25 19:24 onward) records each result and is not part of the public release.

## Correction, 2026-12-26 02:30 (before any test run)

The statement "the test half has not been scored by any run" is not literally true. The daily warm-up year (2023) has the same eval shards as weekly-test weeks 2023-01-02 .. 2023-12-25 (identical token and document-index SHA-256s), and every daily dev run scored `warmyear[-8:]` (weekly-test weeks 2023-11-06 .. 2023-12-25) as an aggregate diagnostic (`warmup_heldout_bpb`), from the daily parent, with no training on them. The weekly recipes were committed (75b3ab3, 12-26 00:0x) before any daily result was logged. The diagnostic is now disabled on daily. All 131 official weekly-test weeks are kept; a secondary sensitivity analysis excludes those 8 weeks from the test mean (training trajectory unchanged).

## Preregistered test analysis

- Runs: the 12 jobs in `test-run-manifest.json`, each trains through dev and continues into test with stream state preserved; frozen = the warm parent with `--passes 0` throughout. Same parents, verified by SHA-256 before scoring (`--expect-parent`).
- Coverage check: exactly 261 weekly and 731 daily periods, ordered as `Track.periods()`; first test ids 2022-07-04 (weekly) and 2024-12-31 (daily).
- Primary statistic per seed: `src/marathon/stats.py compare()` on the chronological test ids (13-week / 28-day blocks), unrounded.
- A track-level replay win over naive requires BOTH seeds to satisfy compare() (mean <= -0.003 and interval upper end < 0); otherwise the result is reported as mixed or inconclusive. Same rule for naive over frozen.
- Accounting: weekly naive and replay run under the same 4x ceiling but realize different compute (about 1,458 vs 3,030 test updates); daily naive and replay both realize about 1,357. Improvements are attributed to the recipe, not to replay alone.
- No tuning on test, ever. The table is published whatever the outcome.

## Correction 2, 2026-12-26 03:20: parent identity during selection

Selection runs submitted at the same time raced the parent cache, and some trained their own parent (base training is not bitwise deterministic across pods). Fingerprints (archive held-out BPB, period-0 BPB):
- weekly s42: one parent throughout (1.29005 / 1.56650), SHA 37ff0dad.
- weekly s2026: the cached parent (SHA ac2c0172; 1.28875 / 1.57166) was used by every s2026 selection run except the first frozen (1.29034) and first naive at 1.2e-3 (1.28896). The parent table above lists the frozen run's 1.2903 / 1.5577; the official parent is 1.2888 / 1.5574, and its frozen dev BPB is 1.5842 (not 1.5838).
- daily s42: three parents. Cached A (cache key d115bc2e, file SHA 51336cb2; 1.27304 / 1.71208): frozen, replay uni25. B (1.27437 / 1.71086): lr 1e-4, 6e-4, 3e-4 x2. C (1.27445 / 1.70777): lr 2e-4, 3e-4, replay uni50 at 2e-4 and 3e-4. The daily recipe choice compared naive 2e-4 and replay 2e-4 on the same parent C, so the selection is paired; naive-vs-frozen on daily s42 dev crossed parents.
- daily s2026: one parent (SHA d129a312; 1.27530 / 1.71661).
Parent-to-parent variation reaches 0.004 BPB at period 0, above the 0.003 bar, so only same-parent comparisons are meaningful. All 12 test runs load the cached parents with a SHA-256 check (--expect-parent), so every test comparison is within one parent per track and seed.
