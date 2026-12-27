"""High-Quality & Educational Content Scoring (v3): Zero-Dep Heuristic Edu Scorer + Strictly Causal Base-Era DCLM Classifier.

Inspired by FineWeb-Edu and DCLM-fastText, with a strict causal guarantee:
1. `score_educational_quality(text, domain)`: fast, zero-dependency continuous score in [0, 1] measuring
   explanatory discourse, information density, sentence clarity, vocabulary richness, and anti-clickbait purity.
2. `CausalQualityClassifier`: a DCLM-style hashed word/bigram logistic classifier trained STRICTLY on
   Base-Era (1980–2000) high-signal documents vs. noisy/low-quality documents — zero future vocabulary leakage!
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import xxhash

from .schema import BASE_ERA_END, Document, Domain

# Analytical / explanatory / technical discourse cues (timeless English prose markers, 1980–2026)
_EXPLANATORY_CUES = frozenset({
    "therefore", "however", "furthermore", "consequently", "moreover", "whereas",
    "although", "because", "specifically", "respectively", "significantly",
    "demonstrates", "demonstrated", "evidence", "analysis", "mechanism",
    "hypothesis", "experiment", "experimental", "empirical", "theoretical",
    "equation", "theorem", "proof", "algorithm", "architecture", "protocol",
    "specification", "implementation", "measurement", "measurements", "observed",
    "indicates", "suggests", "conclusion", "summary", "overview", "methodology",
    "framework", "principle", "principles", "definition", "defined", "comparison",
    "compared", "contrast", "relationship", "correlation", "distribution",
    "statistical", "regulation", "legislation", "statute", "precedent", "opinion",
    "monetary", "inflation", "policy", "committee", "economic", "fiscal",
    "historical", "century", "context", "interpretation", "perspective",
})

# Low-quality promotional / SEO / clickbait / scraper-junk cues
_PROMO_JUNK_RE = re.compile(
    r"\b(?:buy\s+now|order\s+now|click\s+here|limited\s+time\s+offer|free\s+shipping|"
    r"discount\s+code|promo\s+code|add\s+to\s+cart|checkout\s+now|sign\s+up\s+for\s+free|"
    r"subscribe\s+today|don'?t\s+miss\s+out|sponsored\s+content|affiliate\s+link|"
    r"cheap\s+viagra|casino\s+bonus|make\s+money\s+fast|work\s+from\s+home\s+earn|"
    r"follow\s+us\s+on|like\s+and\s+subscribe|leave\s+a\s+reply|post\s+a\s+comment)\b",
    re.IGNORECASE,
)

# High-signal domain prior bonus (reflects editorial / peer-review curation)
_DOMAIN_QUALITY_PRIOR: dict[str, float] = {
    Domain.SCIENCE.value: 0.08,
    Domain.STANDARDS.value: 0.08,
    Domain.LAW.value: 0.06,
    Domain.POLICY.value: 0.05,
    Domain.WIKI.value: 0.05,
    Domain.FINANCE.value: 0.04,
    Domain.NEWS.value: 0.03,
    Domain.CODE.value: 0.02,
    Domain.WEB.value: 0.00,
    Domain.FORUM.value: -0.02,
}

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9'-]{1,}")
_SENT_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")


def score_educational_quality(text: str, domain: str | Domain = Domain.WEB) -> float:
    """Compute a continuous informational/educational quality score in [0.0, 1.0].

    Rewards coherent, multi-sentence, information-dense explanatory prose and penalizes
    thin stubs, keyword-stuffed SEO/clickbait, noisy logs, and fragmented text.
    """
    if not text or len(text) < 80:
        return 0.0

    words = [w.lower() for w in _WORD_RE.findall(text[:12_000])]
    n_words = len(words)
    if n_words < 15:
        return 0.05

    # 1. Explanatory / analytical discourse cue density (saturated smoothly)
    cue_hits = sum(1 for w in words if w in _EXPLANATORY_CUES)
    cue_rate = cue_hits / n_words
    # ~1.5% explanatory markers is typical of clear encyclopedia / technical / journalism prose
    discourse_score = min(1.0, cue_rate / 0.020)

    # 2. Root Type-Token Ratio (Guiraud's R = V / sqrt(N)) — length-invariant lexical richness!
    # Clean informative English prose typically sits at R in [5.5, 11.5]; repetitive text < 4.0
    unique_words = len(set(words))
    guiraud_r = unique_words / math.sqrt(n_words)
    lexical_score = min(1.0, max(0.0, (guiraud_r - 3.5) / 5.5))

    # 3. Sentence structure & clarity (ideal mean sentence length: 12-35 words)
    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(text[:12_000]) if len(s.strip().split()) >= 4]
    if len(sentences) >= 2:
        mean_sent_words = sum(len(s.split()) for s in sentences) / len(sentences)
        if 10.0 <= mean_sent_words <= 36.0:
            sentence_score = 1.0
        elif mean_sent_words < 10.0:
            sentence_score = max(0.2, mean_sent_words / 10.0)
        else:
            sentence_score = max(0.25, 1.0 - (mean_sent_words - 36.0) / 80.0)
    else:
        sentence_score = 0.25

    # 4. Substance / long-form depth (smooth ramp from 30 -> 300 words)
    substance_score = min(1.0, max(0.0, (n_words - 20) / 260.0))

    # 5. Paragraph coherence (well-structured prose vs single wall or fragmented single-word lines)
    paras = [p.strip() for p in text.split("\n\n") if len(p.strip()) >= 40]
    para_score = min(1.0, len(paras) / 3.0) if paras else 0.3

    # 6. Promotional / SEO / spam penalty
    promo_hits = len(_PROMO_JUNK_RE.findall(text[:12_000]))
    promo_penalty = min(0.55, promo_hits * 0.18)

    # 7. ALL-CAPS shouting penalty
    alpha_chars = [c for c in text[:6000] if c.isalpha()]
    upper_ratio = sum(1 for c in alpha_chars if c.isupper()) / max(1, len(alpha_chars))
    caps_penalty = 0.25 if upper_ratio > 0.45 else (0.10 if upper_ratio > 0.30 else 0.0)

    dom_key = domain.value if isinstance(domain, Domain) else str(domain)
    dom_prior = _DOMAIN_QUALITY_PRIOR.get(dom_key, 0.0)

    raw = (
        0.24 * discourse_score
        + 0.24 * lexical_score
        + 0.22 * sentence_score
        + 0.18 * substance_score
        + 0.12 * para_score
        + dom_prior
        - promo_penalty
        - caps_penalty
    )
    return round(max(0.0, min(1.0, raw)), 4)


class CausalQualityClassifier:
    """Strictly causal Base-Era-Only (<=2000) DCLM-style hashed n-gram logistic quality classifier.

    Zero external ML dependencies (pure NumPy + xxHash), trains in <2 seconds on CPU,
    and enforces a hard causal guard refusing any training document from after `base_era_end` (<=2000).
    """

    def __init__(
        self,
        weights: np.ndarray,
        bias: float,
        num_buckets: int = 8192,
        trained_years: list[int] | None = None,
    ) -> None:
        self.weights = weights.astype(np.float32)
        self.bias = float(bias)
        self.num_buckets = int(num_buckets)
        self.trained_years = sorted(set(trained_years or []))

    def _featurize(self, text: str) -> dict[int, float]:
        """Extract L2-normalized hashed unigram + bigram features."""
        words = [w.lower() for w in _WORD_RE.findall(text[:8000])][:400]
        if not words:
            return {}
        counts: dict[int, float] = {}
        nb = self.num_buckets
        for i, w in enumerate(words):
            b1 = xxhash.xxh32_intdigest(w.encode("utf-8")) % nb
            counts[b1] = counts.get(b1, 0.0) + 1.0
            if i + 1 < len(words):
                bg = f"{w}_{words[i + 1]}"
                b2 = xxhash.xxh32_intdigest(bg.encode("utf-8")) % nb
                counts[b2] = counts.get(b2, 0.0) + 0.7
        norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
        return {k: v / norm for k, v in counts.items()}

    def predict_proba(self, text: str) -> float:
        """Return probability in [0.0, 1.0] that `text` is high-quality informative prose."""
        feats = self._featurize(text)
        if not feats:
            return 0.0
        logit = self.bias + sum(float(self.weights[k]) * v for k, v in feats.items())
        logit = max(-20.0, min(20.0, logit))
        return round(1.0 / (1.0 + math.exp(-logit)), 4)

    @classmethod
    def train(
        cls,
        positives: Iterable[tuple[str, int]],
        negatives: Iterable[tuple[str, int]],
        num_buckets: int = 8192,
        epochs: int = 12,
        lr: float = 0.35,
        l2: float = 1e-4,
        base_era_end: int = BASE_ERA_END,
    ) -> "CausalQualityClassifier":
        """Train a causal DCLM-style quality classifier strictly on Base-Era (<=2000) examples.

        Each item in `positives` / `negatives` is `(text, year)`. Raises `PermissionError`
        if any training example comes from after `base_era_end`.
        """
        if base_era_end > BASE_ERA_END:
            raise PermissionError(
                f"Causal violation: base_era_end={base_era_end} exceeds BASE_ERA_END={BASE_ERA_END}."
            )
        samples: list[tuple[str, float]] = []
        years: set[int] = set()
        for text, yr in positives:
            if yr > base_era_end:
                raise PermissionError(
                    f"Causal violation: positive training example from year {yr} > {base_era_end}."
                )
            samples.append((text, 1.0))
            years.add(yr)
        for text, yr in negatives:
            if yr > base_era_end:
                raise PermissionError(
                    f"Causal violation: negative training example from year {yr} > {base_era_end}."
                )
            samples.append((text, 0.0))
            years.add(yr)

        if not samples:
            raise ValueError("Cannot train CausalQualityClassifier on empty samples.")

        model = cls(weights=np.zeros(num_buckets, dtype=np.float32), bias=0.0, num_buckets=num_buckets, trained_years=sorted(years))
        featurized = [(model._featurize(txt), label) for txt, label in samples]

        rng = np.random.default_rng(42)
        indices = np.arange(len(featurized))
        for ep in range(epochs):
            rng.shuffle(indices)
            step_lr = lr / (1.0 + 0.15 * ep)
            for idx in indices:
                feats, y = featurized[int(idx)]
                if not feats:
                    continue
                logit = model.bias + sum(float(model.weights[k]) * v for k, v in feats.items())
                logit = max(-20.0, min(20.0, logit))
                pred = 1.0 / (1.0 + math.exp(-logit))
                err = pred - y
                model.bias -= step_lr * err
                for k, v in feats.items():
                    model.weights[k] -= step_lr * (err * v + l2 * float(model.weights[k]))
        return model

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Store sparse non-zero weights for compact JSON
        nz = {str(int(i)): round(float(w), 5) for i, w in enumerate(self.weights) if abs(float(w)) > 1e-5}
        payload = {
            "version": 1,
            "num_buckets": self.num_buckets,
            "bias": round(self.bias, 6),
            "trained_years": self.trained_years,
            "weights_sparse": nz,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "CausalQualityClassifier":
        data = json.loads(path.read_text(encoding="utf-8"))
        nb = int(data["num_buckets"])
        w = np.zeros(nb, dtype=np.float32)
        for k, v in data.get("weights_sparse", {}).items():
            w[int(k)] = float(v)
        return cls(
            weights=w,
            bias=float(data.get("bias", 0.0)),
            num_buckets=nb,
            trained_years=list(data.get("trained_years", [])),
        )


def train_causal_classifier_from_base_era(
    docs: Iterable[Document],
    base_era_end: int = BASE_ERA_END,
) -> CausalQualityClassifier:
    """Auto-train a causal quality classifier from Base-Era documents (gold domains vs low-edu docs)."""
    gold_domains = {Domain.SCIENCE, Domain.STANDARDS, Domain.LAW, Domain.POLICY, Domain.WIKI}
    positives: list[tuple[str, int]] = []
    negatives: list[tuple[str, int]] = []
    for d in docs:
        if d.year > base_era_end:
            continue
        edu = score_educational_quality(d.text, d.domain)
        if d.domain in gold_domains and edu >= 0.45 and len(d.text) >= 150:
            positives.append((d.text, d.year))
        elif edu < 0.30:
            negatives.append((d.text, d.year))
    if not negatives:
        # Synthesize timeless negative boilerplate/SEO contrast samples tagged at 1995
        negatives = [
            ("Buy now discount offer click here subscribe today free shipping limited time offer.", 1995),
            ("Home | About | Contact | Privacy Policy | Terms of Use | Sign In | Register | Menu", 1995),
            ("Error 404 page not found javascript is disabled please enable cookies to continue.", 1995),
            ("Item 1 Item 2 Item 3 Item 4 Item 5 Item 6 Item 7 Item 8 Item 9 Item 10", 1995),
        ]
    return CausalQualityClassifier.train(positives=positives, negatives=negatives, base_era_end=base_era_end)
