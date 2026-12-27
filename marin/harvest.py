"""Harvest a bounded subset of speedrun_10b, checkpointing every source-year."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from chronicle.build.connectors import get_connector
from store import read, upload, write

# Avoid retrospective FineWeb-Edu and citation-ranked OpenAlex.
GROUPS = {
    "pilot": dict(
        ecb_speeches=200,
        rfc=300,
        nasa_ntrs=50,
        worldbank=50,
        federal_register=50,
        inspire_hep=100,
        pubmed=100,
        hackernews=100,
    ),
    "web": dict(hf_fineweb=1500),
    "fulltext": dict(rfc=45, caselaw=30, hansard=20, fomc=25),
}


def harvest(name):
    connector = get_connector(name)
    if group == "fulltext" and name == "rfc":
        connector.fetch_full_text = True
    limit = GROUPS[group][name]
    errors = 0
    years = list(range(connector.start_year, connector.end_year + 1))
    # Check coverage in several eras before filling out the entire period.
    for year in sorted(years, key=lambda y: y not in (1980, 1995, 2001, 2012, 2025, 2026)):
        key = f"{prefix}/{name}/{year}"
        if read(key + ".json"):
            continue
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            try:
                n, tokens = connector.harvest(out, year, year, limit, resume=False)
            except Exception as exc:
                print(name, year, type(exc).__name__, str(exc)[:180], flush=True)
                errors += 1
                if errors >= 3:
                    print("stopping", name, "after 3 consecutive errors", flush=True)
                    return
                continue
            errors = 0
            item = dict(year=year, source=name, docs=n, tokens=tokens, limit=limit)
            if n:
                raw = out / "raw" / f"year={year}" / f"{name}.jsonl.zst"
                item.update(upload(raw, key + ".jsonl.zst"))
            write(key + ".json", item)
            print(name, year, n, tokens, flush=True)
            time.sleep(0.5)


if __name__ == "__main__":
    group, prefix = sys.argv[1:]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(harvest, GROUPS[group]))
