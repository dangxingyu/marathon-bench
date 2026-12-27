"""Chronicle build engine: connectors, causal hygiene, deduplication, tokenizer and export for the dated archive."""

from .schema import Document, Domain

__version__ = "1.0.0"

__all__ = ["Document", "Domain", "__version__"]


def __getattr__(name):  # pre-1.0 snapshot client and anchor benchmark, absent from the public release
    if name == "ChronicleClient":
        from .client import ChronicleClient
        return ChronicleClient
    if name in ("AnchorSubmission", "BenchmarkRun", "TemporalLeakageError"):
        from . import benchmark
        return getattr(benchmark, name)
    raise AttributeError(name)
