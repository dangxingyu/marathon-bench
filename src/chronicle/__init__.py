"""Chronicle: time-ordered token shards for Marathon.

A track is a sequence of periods (weeks or days). Each period has a train split
and an eval split. Each split stores packed uint16 tokens plus a document index.

    track = chronicle.open("/path/to/weekly")
    for period in track.periods():
        ...                                   # score period.eval first
        for x, y in period.train.batches(64, 1024, seed=0):
            ...                               # then train on period.train

The loader never opens a period's files until that period is requested, and
`track.history(period)` returns only strictly earlier train splits.
"""

from .format import DOC_DTYPE, read_tokens, write_split
from .track import Period, Split, Track, open

__all__ = ["DOC_DTYPE", "Period", "Split", "Track", "open", "read_tokens", "write_split"]
