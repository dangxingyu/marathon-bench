"""Time-gated SQLite FTS5 search index supporting exact second-level `snapshot_as_of` & incremental upserts."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from typing import Any, Iterable

from .pipeline import load_year_split
from .schema import ANCHOR_END, BASE_ERA_START, Document
from .temporal import parse_as_of, year_end_epoch, year_start_epoch


# Ranking must not depend on documents beyond the cutoff. SQLite's bm25() uses corpus-wide statistics (document
# count, term document frequencies, average length), so documents from the future changed the ORDER of past results
# even though they were never returned (audit 2026-12-21). `search` therefore gathers the visible matches only and
# scores them itself: IDF from the visible corpus at the cutoff, term frequencies and lengths from the candidates.
BM25_K1 = 1.2
BM25_B = 0.75
MAX_CANDIDATES = 5000


def _fts_terms(conn: sqlite3.Connection, texts: list[str]) -> list[dict[str, int]]:
    """Tokenize texts with the index's own tokenizer; return per-text {term: count} (term = stemmed FTS5 token)."""
    conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp.q_fts USING fts5(body, tokenize='porter unicode61')")
    conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp.q_vocab USING fts5vocab(temp, q_fts, instance)")
    conn.execute("DELETE FROM temp.q_fts")
    conn.executemany("INSERT INTO temp.q_fts(rowid, body) VALUES (?, ?)", list(enumerate(texts, start=1)))
    out: list[dict[str, int]] = [dict() for _ in texts]
    for doc, term, n in conn.execute("SELECT doc, term, count(*) FROM temp.q_vocab GROUP BY doc, term"):
        out[doc - 1][term] = n
    return out


class TimeGatedIndex:
    """Zero-dependency local full-text search index enforcing `available_after_epoch <= snapshot_as_of`."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS docs (
                rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT UNIQUE NOT NULL,
                year INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                source TEXT NOT NULL,
                domain TEXT NOT NULL,
                title TEXT NOT NULL,
                text TEXT NOT NULL,
                url TEXT NOT NULL,
                causal_proof TEXT NOT NULL,
                token_count INTEGER NOT NULL,
                split TEXT NOT NULL,
                topic_cluster TEXT NOT NULL,
                time_precision TEXT NOT NULL DEFAULT 'second',
                available_after_epoch INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_docs_year_split ON docs(year, split);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_docs_avail ON docs(available_after_epoch);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_docs_domain ON docs(domain);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_docs_topic ON docs(year, topic_cluster);")
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
                title,
                text,
                content='docs',
                content_rowid='rowid',
                tokenize='porter unicode61'
            );
            """
        )

    def build_from_shards(self, data_dir: Path) -> int:
        """Rebuild the FTS5 index from all year-partitioned Parquet shards."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.db_path.exists():
            self.db_path.unlink()

        conn = sqlite3.connect(self.db_path)
        try:
            self._ensure_schema(conn)
            total = 0
            for year in range(BASE_ERA_START, ANCHOR_END + 1):
                for split in ("train", "eval"):
                    docs = load_year_split(data_dir, year, split)
                    if not docs:
                        continue
                    conn.executemany(
                        """
                        INSERT INTO docs (
                            doc_id, year, timestamp, source, domain,
                            title, text, url, causal_proof, token_count,
                            split, topic_cluster, time_precision, available_after_epoch
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                d.doc_id,
                                d.year,
                                d.timestamp,
                                d.source,
                                d.domain.value,
                                d.title,
                                d.text,
                                d.url,
                                d.causal_proof,
                                d.token_count,
                                d.split,
                                d.topic_cluster,
                                d.time_precision,
                                d.available_after_epoch,
                            )
                            for d in docs
                        ],
                    )
                    total += len(docs)

            conn.execute("INSERT INTO docs_fts(docs_fts) VALUES('rebuild');")
            conn.commit()
            return total
        finally:
            conn.close()

    def upsert_documents(self, docs: Iterable[Document]) -> int:
        """Incrementally insert new documents (ignoring duplicate `doc_id`) and update FTS5."""
        doc_list = list(docs)
        if not doc_list:
            return 0
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        try:
            self._ensure_schema(conn)
            inserted = 0
            for d in doc_list:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO docs (
                        doc_id, year, timestamp, source, domain,
                        title, text, url, causal_proof, token_count,
                        split, topic_cluster, time_precision, available_after_epoch
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        d.doc_id,
                        d.year,
                        d.timestamp,
                        d.source,
                        d.domain.value,
                        d.title,
                        d.text,
                        d.url,
                        d.causal_proof,
                        d.token_count,
                        d.split,
                        d.topic_cluster,
                        d.time_precision,
                        d.available_after_epoch,
                    ),
                )
                if cur.rowcount > 0:
                    rowid = cur.lastrowid
                    conn.execute(
                        "INSERT INTO docs_fts(rowid, title, text) VALUES (?, ?, ?)",
                        (rowid, d.title, d.text),
                    )
                    inserted += 1
            conn.commit()
            return inserted
        finally:
            conn.close()

    def search(
        self,
        query: str,
        as_of_year: int | None = None,
        snapshot_as_of: str | int | None = None,
        min_year: int = BASE_ERA_START,
        domain: str | None = None,
        topic: str | None = None,
        split: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Full-text search strictly restricted to `min_epoch <= available_after_epoch <= max_epoch`."""
        if snapshot_as_of is not None:
            max_epoch = parse_as_of(snapshot_as_of)
        elif as_of_year is not None:
            max_epoch = year_end_epoch(as_of_year)
        else:
            max_epoch = year_end_epoch(ANCHOR_END)
        min_epoch = year_start_epoch(min_year)

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            clauses = ["d.available_after_epoch >= ?", "d.available_after_epoch <= ?"]
            params: list[Any] = [min_epoch, max_epoch]
            if domain:
                clauses.append("d.domain = ?")
                params.append(domain)
            if topic:
                clauses.append("d.topic_cluster LIKE ?")
                params.append(f"%{topic}%")
            if split:
                clauses.append("d.split = ?")
                params.append(split)

            where_sql = " AND ".join(clauses)
            # Candidates: every visible match, newest first (an order that ignores the future), capped.
            sql = f"""
                SELECT
                    d.doc_id, d.year, d.timestamp, d.source, d.domain,
                    d.title, d.text, d.url, d.causal_proof, d.token_count,
                    d.split, d.topic_cluster, d.time_precision, d.available_after_epoch
                FROM docs_fts
                JOIN docs d ON d.rowid = docs_fts.rowid
                WHERE docs_fts MATCH ? AND {where_sql}
                ORDER BY d.available_after_epoch DESC, d.rowid DESC
                LIMIT ?
            """
            rows = [dict(r) for r in conn.execute(sql, [query, *params, MAX_CANDIDATES]).fetchall()]
            if not rows:
                return []
            # Visible corpus statistics at the cutoff.
            n_visible = conn.execute(f"SELECT count(*) FROM docs d WHERE {where_sql}", params).fetchone()[0]
            q_terms = [t for t in _fts_terms(conn, [query])[0] if t.lower() not in {"or", "and", "not", "near"}]
            idf: dict[str, float] = {}
            for t in q_terms:
                df = conn.execute(
                    f"""SELECT count(*) FROM docs_fts JOIN docs d ON d.rowid = docs_fts.rowid
                        WHERE docs_fts MATCH ? AND {where_sql}""",
                    ['"' + t.replace('"', '""') + '"', *params],
                ).fetchone()[0]
                idf[t] = math.log(1.0 + (n_visible - df + 0.5) / (df + 0.5))
            tfs = _fts_terms(conn, [f"{r['title']} {r['text']}" for r in rows])
            lens = [sum(tf.values()) for tf in tfs]
            avgdl = (sum(lens) / len(lens)) or 1.0
            for r, tf, dl in zip(rows, tfs, lens):
                score = 0.0
                for t in q_terms:
                    f = tf.get(t, 0)
                    if f:
                        score += idf[t] * f * (BM25_K1 + 1) / (f + BM25_K1 * (1 - BM25_B + BM25_B * dl / avgdl))
                r["rank"] = -score  # same sign convention as SQLite bm25(): lower is better
            rows.sort(key=lambda r: (r["rank"], -r["available_after_epoch"], r["doc_id"]))
            return rows[:limit]
        finally:
            conn.close()

    def stream_window(
        self,
        start_epoch: int,
        end_epoch: int,
        domain: str | None = None,
        split: str | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Return documents that became available in the half-open window `[start_epoch, end_epoch)`.

        Convention (shared with `temporal.window_bounds` and `build_hf_tracks` minute tracks): a window holds
        every document with `start_epoch <= available_after_epoch < end_epoch`. Back-to-back windows
        `[a, b)` and `[b, c)` therefore partition time: a document stamped exactly on the boundary second `b`
        appears only in the later window. This matches the year convention in `temporal.py` (a year is
        `[year_start_epoch(y), year_start_epoch(y + 1))` and its snapshot `as_of` is `year_end_epoch(y)`,
        one second before the next start): everything in `[start, end)` is visible at `as_of = end - 1`.
        (Until 2026-12-21 this was the closed interval `[start, end]`, which double-counted boundary documents.)
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            clauses = ["available_after_epoch >= ?", "available_after_epoch < ?"]
            params: list[Any] = [start_epoch, end_epoch]
            if domain:
                clauses.append("domain = ?")
                params.append(domain)
            if split:
                clauses.append("split = ?")
                params.append(split)
            where_sql = " AND ".join(clauses)
            rows = conn.execute(
                f"""
                SELECT
                    doc_id, year, timestamp, source, domain, title, text, url,
                    causal_proof, token_count, split, topic_cluster,
                    time_precision, available_after_epoch
                FROM docs
                WHERE {where_sql}
                ORDER BY available_after_epoch ASC, doc_id ASC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def topics_for_year(self, year: int) -> list[dict[str, Any]]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                """
                SELECT topic_cluster, COUNT(*) AS doc_count, SUM(token_count) AS tokens
                FROM docs
                WHERE year = ?
                GROUP BY topic_cluster
                ORDER BY doc_count DESC
                """,
                [year],
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def year_summary(self, max_year: int) -> list[dict[str, Any]]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                """
                SELECT
                    year,
                    COUNT(*) AS total_docs,
                    SUM(CASE WHEN split = 'train' THEN 1 ELSE 0 END) AS train_docs,
                    SUM(CASE WHEN split = 'eval' THEN 1 ELSE 0 END) AS eval_docs,
                    SUM(token_count) AS total_tokens
                FROM docs
                WHERE year <= ?
                GROUP BY year
                ORDER BY year ASC
                """,
                [max_year],
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()
