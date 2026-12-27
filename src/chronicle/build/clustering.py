"""Lightweight year-level TF-IDF topic clustering & automatic label assignment."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from .schema import Document

_TOKEN_RE = re.compile(r"[a-z][a-z0-9_]{2,}")

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "with", "this", "from", "are", "was", "were", "have",
        "has", "had", "not", "but", "they", "their", "which", "will", "would", "can", "could",
        "about", "into", "more", "than", "also", "been", "being", "such", "may", "most",
        "only", "over", "some", "these", "those", "when", "where", "while", "what", "who",
        "how", "our", "out", "use", "used", "using", "all", "any", "new", "one", "two",
        "first", "year", "years", "time", "after", "before", "between", "through", "other",
        "there", "here", "each", "both", "many", "much", "very", "well", "just", "should",
        "based", "data", "system", "systems", "paper", "study", "results", "methods",
        "http", "https", "www", "com", "org", "html", "wiki", "wikipedia",
    }
)


def _tokenize_for_clustering(doc: Document) -> list[str]:
    text = f"{doc.title} {doc.title} {doc.text[:2500]}".lower()
    return [t for t in _TOKEN_RE.findall(text) if t not in _STOPWORDS and not t.isdigit()]


def _cosine_sim(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    return sum(v * vec_b.get(k, 0.0) for k, v in vec_a.items())


def _normalize(vec: dict[str, float]) -> dict[str, float]:
    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm == 0.0:
        return {}
    return {k: v / norm for k, v in vec.items()}


def cluster_year_documents(
    docs: list[Document],
    max_clusters: int = 8,
    iterations: int = 6,
) -> dict[str, int]:
    """Cluster documents within a single year into topic buckets via sparse TF-IDF spherical K-Means.

    Mutates `doc.topic_cluster` in place to `<dominant_domain>:<top_kw1>-<top_kw2>`
    and returns `{topic_cluster: doc_count}` summary for manifest reporting.
    """
    n = len(docs)
    if n == 0:
        return {}
    if n < 4:
        summary: dict[str, int] = defaultdict(int)
        for d in docs:
            toks = _tokenize_for_clustering(d)
            top = [w for w, _ in Counter(toks).most_common(2)]
            label = f"{d.domain.value}:{'-'.join(top)}" if top else d.domain.value
            d.topic_cluster = label
            summary[label] += 1
        return dict(summary)

    # 1. Build sparse TF-IDF vectors (top 60 terms per doc for speed & low memory)
    doc_tokens = [_tokenize_for_clustering(d) for d in docs]
    df: Counter[str] = Counter()
    for toks in doc_tokens:
        df.update(set(toks))

    vectors: list[dict[str, float]] = []
    for toks in doc_tokens:
        tf = Counter(toks)
        if not tf:
            vectors.append({})
            continue
        scored = {
            term: (1.0 + math.log(count)) * math.log((n + 1.0) / (df[term] + 1.0) + 1.0)
            for term, count in tf.items()
        }
        top_terms = dict(sorted(scored.items(), key=lambda kv: kv[1], reverse=True)[:60])
        vectors.append(_normalize(top_terms))

    # 2. Choose deterministic K and spread initial centroids via farthest-first seeding
    k = min(max_clusters, max(2, int(round(math.sqrt(n / 2.0)))))
    centroids: list[dict[str, float]] = [vectors[0]]
    chosen = {0}
    while len(centroids) < k:
        best_idx = -1
        best_min_sim = 2.0
        for idx, vec in enumerate(vectors):
            if idx in chosen:
                continue
            max_sim = max(_cosine_sim(vec, c) for c in centroids)
            if max_sim < best_min_sim:
                best_min_sim = max_sim
                best_idx = idx
        if best_idx == -1:
            break
        chosen.add(best_idx)
        centroids.append(vectors[best_idx])

    # 3. Spherical K-Means iterations
    assignments = [0] * n
    for _ in range(iterations):
        changed = False
        for i, vec in enumerate(vectors):
            best_c = 0
            best_sim = -1.0
            for c_idx, centroid in enumerate(centroids):
                sim = _cosine_sim(vec, centroid)
                if sim > best_sim:
                    best_sim = sim
                    best_c = c_idx
            if assignments[i] != best_c:
                assignments[i] = best_c
                changed = True
        if not changed:
            break

        # Recompute centroids
        sums: list[dict[str, float]] = [defaultdict(float) for _ in range(len(centroids))]
        for i, c_idx in enumerate(assignments):
            for term, val in vectors[i].items():
                sums[c_idx][term] += val
        for c_idx in range(len(centroids)):
            if sums[c_idx]:
                top_c = dict(sorted(sums[c_idx].items(), key=lambda kv: kv[1], reverse=True)[:80])
                centroids[c_idx] = _normalize(top_c)

    # 4. Name each cluster by dominant domain + top 2 TF-IDF centroid terms
    cluster_docs: dict[int, list[int]] = defaultdict(list)
    for i, c_idx in enumerate(assignments):
        cluster_docs[c_idx].append(i)

    summary_counts: dict[str, int] = defaultdict(int)
    for c_idx, member_indices in cluster_docs.items():
        dom_counts = Counter(docs[i].domain.value for i in member_indices)
        dom = dom_counts.most_common(1)[0][0]
        top_terms = [
            t for t, _ in sorted(centroids[c_idx].items(), key=lambda kv: kv[1], reverse=True)[:2]
        ]
        label = f"{dom}:{'-'.join(top_terms)}" if top_terms else dom
        for i in member_indices:
            docs[i].topic_cluster = label
        summary_counts[label] += len(member_indices)

    return dict(sorted(summary_counts.items(), key=lambda kv: kv[1], reverse=True))
