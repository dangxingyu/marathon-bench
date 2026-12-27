"""Marathon scoring: per-period bits per byte on Chronicle eval splits, and the headline comparison."""

from .score import CONTEXT_RULES, score_split
from .stats import block_bootstrap, compare, marathon_score

__all__ = ["CONTEXT_RULES", "block_bootstrap", "compare", "marathon_score", "score_split"]
