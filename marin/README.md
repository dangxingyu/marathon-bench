# Building Chronicle v4 and running the baselines on Iris

These scripts built Chronicle v4 and ran the Marathon v1 baselines on an Iris
cluster (Kubernetes with Kueue) with S3-compatible object storage. They are
published so every step can be read and rerun; you do not need them to use the
benchmark, since the token shards and parents are on Hugging Face.

## Setup

```bash
cp marin/site.env.example marin/site.env     # then fill in the bucket, prefix and iris location
export AWS_PROFILE=...                       # credentials for that bucket
```

`marin/env.sh` loads `site.env`; every submit script sources it and forwards
`MARATHON_BUCKET` and `MARATHON_ROOT` to the pods. Jobs run at scavenger
priority. Job names must start with `tm-` or `tm5-`, a guard against touching
other jobs; change the check in the submit scripts if you use other names.

## 1. Base era: the annual archive

Collect the base-era sources and build the annual archive (cleaned documents,
the base-era quality scorer and the 4,096-id causal BPE tokenizer):

```bash
python3 marin/harvest.py pilot raw/local1        # API sources; needs outbound internet
bash marin/submit.sh tm-patents CLUSTER 0 4 32 20 2700 bulk patents raw/p1
bash marin/submit.sh tm-web CLUSTER 0 4 16 10 2400 harvest web raw/web1
bash marin/submit.sh tm-hn CLUSTER 0 6 20 15 3600 bulk comments raw/hn1 2026
bash marin/submit.sh tm-annual CLUSTER 0 8 40 25 7200 build archives/a2 raw/local1 raw/p1 raw/web1 raw/hn1
```

## 2. Stream sources

CC-NEWS and GH Archive are staged from a host that can reach their servers
(the pods could not resolve them):

```bash
python3 marin/marathon_stage.py both 16                                              # 2019-12-30 .. 2025-12-31
STAGE_FIRST=2019-01-01 STAGE_LAST=2019-12-29 python3 marin/marathon_stage.py both 16  # warm-up year
```

Wikipedia: copy the archives listed in `marin/inputs/wiki-enwiki-2026-12-01.txt`
from `https://dumps.wikimedia.org/other/mediawiki_content_history/enwiki/2026-12-01/xml/7z/`
to `$MARATHON_ROOT/census/input/` in the bucket. Hacker News, arXiv and Stack
Exchange are read from Hugging Face by the map jobs.

## 3. Map, reduce, build

`marathon_driver.py` submits CPU jobs to the cluster named by `CLUSTER` at its top and skips work that is already done, so
rerun each step until it reports nothing left to submit:

```bash
python3 marin/marathon_driver.py map                        # stream, all six sources
MM_PRE=1 MM_SUFFIX=-pre python3 marin/marathon_driver.py map # warm-up year 2019
python3 marin/marathon_driver.py reduce
MM_PRE=1 MM_SUFFIX=-pre python3 marin/marathon_driver.py reduce
MM_VERSION=v4 python3 marin/marathon_driver.py build
```

The build writes `marathon/chronicle-v4/{weekly,daily}.tar` with `manifest.json`
(every split's SHA-256) and `fill.json`.

## 4. Baselines

`marathon_gpu_submit.sh` ships the committed tree to one GPU and runs
`marathon_run.py`, which trains or loads the parent, runs `train_marathon.py`
and writes the receipt to `marathon/runs/VERSION/TRACK/NAME.json`. The twelve
test runs, with their exact arguments, are in
`reports/marathon-v1/test-run-manifest.json`; for example:

```bash
bash marin/marathon_gpu_submit.sh tm5-mt-w-naive-s42 h100 v4 weekly --model nano \
  --base-tokens 124969502 --warm-tokens 20000000 --seed 42 --lr 0.0003 --passes 2 \
  --expect-parent 37ff0dad4a923b25b49e1ab52ff1c1dc34453fb6a3f8aab60d7363d1d707dbd0
```

`--expect-parent` refuses to run unless the cached parent has that SHA-256, so
concurrent jobs never train different parents. Build a new parent with one job
first, then submit the rest.

Tests run on a CPU pod: `bash marin/test_submit.sh tm5-tests`.
