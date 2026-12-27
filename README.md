# Marathon

Marathon measures how well a language model keeps up with the internet when it
can only learn in time order. The data is **Chronicle**: dated text from six
public sources, cut into weekly and daily periods. For every period the model
is first scored on that period's held-out text, then trains on that period's
training text. The score is bits per byte (BPB), averaged over the test half.

Site and leaderboard: <https://dangxingyu.github.io/marathon/>

## Results

Nano class (12.2M parameters, every run starts from the same official parent),
mean test BPB for seeds 42 / 2026. Lower is better.

| Baseline | Recipe | Weekly | Daily |
|---|---|---|---|
| frozen | parent, no training on the stream | 1.5979 / 1.5981 | 1.5865 / 1.5909 |
| naive | Muon; weekly lr 3e-4, 2 passes; daily lr 2e-4, 4 passes | 1.5001 / 1.4994 | 1.5152 / 1.5188 |
| replay | Muon, lr 2e-4, 4 passes, half of each batch from earlier periods | **1.4804 / 1.4797** | **1.5048 / 1.5080** |

Recipes were chosen on the dev half and frozen before the test half was
scored. On the test half, replay beats naive by 0.0197 BPB weekly and
0.0104 / 0.0108 BPB daily, and naive beats frozen by about 0.098 weekly and
0.072 daily. Each comparison passes the win rule below on both seeds. Details:
[reports/marathon-v1/](reports/marathon-v1/).

## Quick start

```bash
git clone https://github.com/dangxingyu/marathon-bench && cd marathon-bench
uv sync --locked --extra speedrun          # Python 3.12, PyTorch
uv run python reproduce.py weekly naive --seed 42
uv run python -m marathon.report runs/weekly-naive-s42.json
```

`reproduce.py` downloads the weekly track (about 300 MB) and the official
parent from Hugging Face, checks both by SHA-256, and runs `train_marathon.py`
with the frozen recipe on one GPU. Add `--limit 10` for a short run over the
first ten weeks.

To work with the data directly:

```python
import chronicle
from chronicle.hub import download_track

track = chronicle.open(download_track("weekly", "data"))
for period in track.periods():          # base era, warm-up year, then the stream
    ...                                 # score period.eval first
    for x, y in period.train.batches(32, 1024, seed=0):
        ...                             # then train on period.train
```

`marathon.score_split` computes per-period BPB with the official windowing, and
`marathon.compare` applies the win rule.

## Tracks

| Track | Base era | Warm-up year | Dev | Test |
|---|---|---|---|---|
| weekly | 1980–2019, 40 annual periods | 52 weeks of 2019 | 130 weeks from 2020-01-06 | 131 weeks from 2022-07-04 |
| daily | 1980–2023, 44 annual periods | 52 weeks of 2023 | 365 days from 2024-01-01 | 366 days from 2024-12-31 |

Sources: Hacker News, CC-NEWS, Wikipedia, arXiv, Stack Exchange and GH Archive,
each with a fixed share of every period. Every document carries the time its
text became public and belongs to the period containing that time. Text is
tokenized with a 4,096-id BPE fitted on 1980–2000 base-era text only. See
[DATA.md](DATA.md) for sources, licenses and how the tracks were built.

## Rules in brief

For each period t, in order: score eval(t) with the current model, then train
on train(t) and, if you like, on earlier train splits. Never train on an eval
split and never read a later period before scoring it.

- **Score**: mean per-period BPB over the test half.
- **Win**: a submission beats a reference when the mean test difference is at
  most −0.003 BPB and the paired block-bootstrap 95% interval (blocks of
  13 weeks or 28 days) lies below zero.
- **Nano class**: start from the official parent of the track; at most
  4 × len(train(t)) token-passes per period, replay included, unused budget
  does not carry over. At most two seeds.

Full rules: [RULES.md](RULES.md).

## Repository

| Path | Contents |
|---|---|
| `train_marathon.py` | reference trainer: base era, warm-up, then score-then-train over the stream; writes a receipt |
| `reproduce.py` | one-command reproduction of a reference baseline |
| `src/chronicle/` | track loader (`chronicle.open`), shard format, Hugging Face download (`chronicle.hub`) |
| `src/chronicle/build/` | the engine behind the data: source connectors, cleaning, deduplication, causal tokenizer |
| `src/marathon/` | scoring (`score_split`), statistics (`compare`), the Nano model, `report` |
| `marin/` | the pipeline that built Chronicle v4 and ran the baselines on an Iris cluster |
| `reports/marathon-v1/` | frozen recipes, preregistered analysis, test results, receipt audit |
| `tests/` | data loader, scoring and leakage checks |

## License

Code: MIT ([LICENSE](LICENSE)). Data: each source keeps its own terms; see
[DATA.md](DATA.md).
