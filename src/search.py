"""SQLite BM25 + optional pretrained dense embeddings, fused by rank."""
from __future__ import annotations

import json
import re
import sqlite3
from functools import lru_cache
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


def _connect(database: Path):
    connection = sqlite3.connect(database)
    connection.row_factory = sqlite3.Row
    return connection


@lru_cache(maxsize=2)
def _embedder(model_name: str):
    try:
        from fastembed import TextEmbedding
    except ImportError as exc:
        raise RuntimeError("Dense mode needs fastembed: pip install -r requirements.txt") from exc
    return TextEmbedding(model_name=model_name, threads=4)


def build(corpus: Path, database: Path, dense: bool = True,
          model_name: str = DEFAULT_MODEL, batch_size: int = 32) -> dict:
    """Build in a temporary location, then publish complete indexes together."""
    database.parent.mkdir(parents=True, exist_ok=True)
    temp = database.with_suffix(".building")
    temp.unlink(missing_ok=True)
    connection = _connect(temp)
    try:
        connection.executescript("""
            CREATE TABLE chunks (rowid INTEGER PRIMARY KEY, id TEXT UNIQUE, title TEXT,
                                 section TEXT, text TEXT, url TEXT, path TEXT, source TEXT);
            CREATE VIRTUAL TABLE chunk_fts USING fts5(title, section, text,
                                 content='chunks', content_rowid='rowid', tokenize='unicode61');
            CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        """)
        count = 0
        with corpus.open(encoding="utf-8") as stream:
            for line in stream:
                chunk = json.loads(line)
                connection.execute("INSERT INTO chunks(id,title,section,text,url,path,source) VALUES(?,?,?,?,?,?,?)",
                                   tuple(chunk[k] for k in ("id", "title", "section", "text", "url", "path", "source")))
                count += 1
        if not count:
            raise ValueError("Empty corpus")
        connection.execute("INSERT INTO chunk_fts(chunk_fts) VALUES('rebuild')")
        connection.execute("INSERT INTO settings VALUES('dense', ?)", (json.dumps(dense),))
        connection.execute("INSERT INTO settings VALUES('model', ?)", (model_name,))
        connection.commit()
        if dense:
            model = _embedder(model_name)
            texts = (f"{row['title']} — {row['section']}: {row['text']}"
                     for row in connection.execute("SELECT title,section,text FROM chunks ORDER BY rowid"))
            # Preallocate on disk to bound memory for large corpora; normalize for cosine similarity.
            iterator = iter(model.embed(texts, batch_size=batch_size))
            first = np.asarray(next(iterator), dtype=np.float32)
            matrix = np.lib.format.open_memmap(database.with_suffix(".vectors.building.npy"),
                                               mode="w+", dtype=np.float32, shape=(count, first.size))
            matrix[0] = first / max(np.linalg.norm(first), 1e-12)
            for index, vector in enumerate(iterator, 1):
                vector = np.asarray(vector, dtype=np.float32)
                matrix[index] = vector / max(np.linalg.norm(vector), 1e-12)
            matrix.flush()
            del matrix
        connection.close()
        temp.replace(database)
        if dense:
            database.with_suffix(".vectors.building.npy").replace(database.with_suffix(".vectors.npy"))
        else:
            database.with_suffix(".vectors.npy").unlink(missing_ok=True)
    except Exception:
        connection.close()
        temp.unlink(missing_ok=True)
        database.with_suffix(".vectors.building.npy").unlink(missing_ok=True)
        raise
    return {"chunks": count, "dense": dense, "model": model_name if dense else None}


def _lexical(conn, question: str, n: int):
    terms = re.findall(r"[\w]+", question, flags=re.UNICODE)
    if not terms:
        return []
    # Quote every term to avoid treating untrusted input as FTS query syntax.
    query = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
    rows = conn.execute("""SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH ?
                          ORDER BY bm25(chunk_fts, 3.0, 2.0, 1.0) LIMIT ?""", (query, n))
    return [row[0] for row in rows]


def _dense(database: Path, question: str, model_name: str, n: int):
    vectors = np.load(database.with_suffix(".vectors.npy"), mmap_mode="r")
    query_vector = np.asarray(next(iter(_embedder(model_name).query_embed(question))), dtype=np.float32)
    query_vector /= max(np.linalg.norm(query_vector), 1e-12)
    scores = vectors @ query_vector
    n = min(n, len(scores))
    return (np.argsort(-scores)[:n] + 1).tolist()


def search(database: Path, question: str, mode: str = "hybrid", k: int = 5,
           candidates: int = 30, path_prefix: str | None = None) -> list[dict]:
    if mode not in ("bm25", "dense", "hybrid"):
        raise ValueError("mode must be bm25, dense, or hybrid")
    conn = _connect(database)
    try:
        settings = dict(conn.execute("SELECT key,value FROM settings"))
        if mode != "bm25" and not json.loads(settings["dense"]):
            raise ValueError("This index has no vectors; build without --lexical-only")
        ranks = {}
        if mode != "dense":
            ranks["bm25"] = _lexical(conn, question, candidates)
        if mode != "bm25":
            ranks["dense"] = _dense(database, question, settings["model"], candidates)
        scores = {}
        for ids in ranks.values():
            for rank, rowid in enumerate(ids, 1):
                scores[rowid] = scores.get(rowid, 0.0) + 1.0 / (60 + rank)
        hits = []
        seen_paths = set()
        for rowid, score in sorted(scores.items(), key=lambda item: -item[1]):
            row = conn.execute("SELECT * FROM chunks WHERE rowid=?", (rowid,)).fetchone()
            if path_prefix and not row["path"].startswith(path_prefix):
                continue
            if row["path"] in seen_paths:
                continue
            seen_paths.add(row["path"])
            hits.append({**dict(row), "score": round(score, 6),
                         "retrievers": [name for name, ids in ranks.items() if rowid in ids]})
            if len(hits) >= k:
                break
        return hits
    finally:
        conn.close()
