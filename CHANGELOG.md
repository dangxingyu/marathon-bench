# Changelog

Versioning follows [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-26

### Added
- **Marathon v1**: fixed-budget continual pretraining benchmark. Each period is scored on its eval split before the model trains on that period; the score is mean bits per byte over the test half. Rules in `RULES.md`.
- **Chronicle v4**: weekly track (40 annual base periods, a 2019 warm-up year, 130 dev weeks from 2020-01-06, 131 test weeks from 2022-07-04) and daily track (44 annual base periods, a 2023 warm-up year, 365 dev days from 2024-01-01, 366 test days from 2024-12-31), from Hacker News, CC-NEWS, Wikipedia, arXiv, Stack Exchange and GH Archive at fixed per-source shares, 1024-token windows plus tail.
- `chronicle` loader (`chronicle.open`) and Hugging Face download (`chronicle.hub`); `marathon` scoring (`score_split`, `compare` with paired block bootstrap, `python -m marathon.report`); `reproduce.py` runs a reference baseline on one GPU.
- Nano class: four official base checkpoints (two seeds per track) and three reference baselines (frozen, naive continual training, replay), with test results in `reports/marathon-v1/`.
