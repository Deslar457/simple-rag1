"""A tiny persistent vector store: SQLite for storage, numpy for cosine search.

No compiled dependencies, so it installs and runs anywhere. Fine for tens of thousands of vectors.
Same shape of API as Chroma: collections with add / query / get / count and simple `where` filters.
"""
import json
import sqlite3

import numpy as np

from config import VECTOR_DB

_cache = {}  # collection name -> (version, ids, docs, metas, matrix)


def _connect():
    VECTOR_DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(VECTOR_DB)
    con.execute("""CREATE TABLE IF NOT EXISTS vectors (
        collection TEXT, id TEXT, document TEXT, metadata TEXT, embedding BLOB,
        PRIMARY KEY (collection, id))""")
    return con


def _version():
    return VECTOR_DB.stat().st_mtime_ns if VECTOR_DB.exists() else 0


class Collection:
    def __init__(self, name):
        self.name = name

    def count(self):
        with _connect() as con:
            return con.execute("SELECT COUNT(*) FROM vectors WHERE collection = ?", (self.name,)).fetchone()[0]

    def add(self, ids, documents, metadatas, embeddings):
        vecs = np.asarray(embeddings, dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
        rows = [(self.name, i, d, json.dumps(m), v.tobytes())
                for i, d, m, v in zip(ids, documents, metadatas, vecs)]
        with _connect() as con:
            con.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?, ?, ?)", rows)
        _cache.pop(self.name, None)

    def get(self, include=None):
        _, ids, docs, metas, _ = self._load()
        return {"ids": ids, "documents": docs, "metadatas": metas}

    def _load(self):
        v = _version()
        hit = _cache.get(self.name)
        if hit and hit[0] == v:
            return hit
        with _connect() as con:
            rows = con.execute("SELECT id, document, metadata, embedding FROM vectors WHERE collection = ?",
                               (self.name,)).fetchall()
        ids = [r[0] for r in rows]
        docs = [r[1] for r in rows]
        metas = [json.loads(r[2]) for r in rows]
        matrix = np.vstack([np.frombuffer(r[3], dtype=np.float32) for r in rows]) if rows else np.zeros((0, 1))
        _cache[self.name] = (v, ids, docs, metas, matrix)
        return _cache[self.name]

    def query(self, query_embeddings, n_results=5, where=None):
        _, ids, docs, metas, matrix = self._load()
        empty = {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
        if not ids:
            return empty
        q = np.asarray(query_embeddings[0], dtype=np.float32)
        q /= np.linalg.norm(q) + 1e-12
        scores = matrix @ q
        if where:
            mask = np.array([all(m.get(k) == val for k, val in where.items()) for m in metas])
            scores = np.where(mask, scores, -np.inf)
        order = [i for i in np.argsort(-scores)[:n_results] if np.isfinite(scores[i])]
        if not order:
            return empty
        return {"ids": [[ids[i] for i in order]], "documents": [[docs[i] for i in order]],
                "metadatas": [[metas[i] for i in order]], "distances": [[float(1 - scores[i]) for i in order]]}


class Client:
    def get_collection(self, name):
        col = Collection(name)
        if col.count() == 0:
            raise KeyError(f"Collection {name} does not exist")
        return col

    def get_or_create_collection(self, name, **_):
        return Collection(name)

    create_collection = get_or_create_collection

    def delete_collection(self, name):
        with _connect() as con:
            con.execute("DELETE FROM vectors WHERE collection = ?", (name,))
        _cache.pop(name, None)
