"""Retrievers: BM25 (keyword baseline) and dense embedding models.

Both return a ranked list of *articles* (not chunks): if an article was split into
3 chunks, its best-scoring chunk decides its rank. This is what we evaluate with
Top-1 / Top-3, and what the API shows to the user.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .text import normalize, tokenize


def load_chunks(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def article_key(chunk: dict) -> str:
    return f"{chunk['law_slug']}:{chunk['article_no']}"


def _collapse(chunks: list[dict], scores: np.ndarray, k: int, allowed: set[str] | None) -> list[dict]:
    order = np.argsort(-scores)
    seen, out = set(), []
    for i in order:
        c = chunks[i]
        if allowed and c["law_slug"] not in allowed:
            continue
        key = article_key(c)
        if key in seen:
            continue
        seen.add(key)
        out.append({**c, "article_key": key, "score": float(scores[i])})
        if len(out) >= k:
            break
    return out


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: list[dict]):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def search(self, query: str, k: int = 5, laws: set[str] | None = None) -> list[dict]:
        scores = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=float)
        return _collapse(self.chunks, scores, k, laws)


# E5-family models were trained with these prefixes; without them quality drops noticeably.
def _prefixes(model_name: str) -> tuple[str, str]:
    n = model_name.lower()
    if "e5" in n:
        return "query: ", "passage: "
    return "", ""


class DenseRetriever:
    def __init__(self, chunks: list[dict], model_name: str, device: str | None = None,
                 batch_size: int = 32, model=None, emb: np.ndarray | None = None):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.chunks = chunks
        self.q_prefix, self.p_prefix = _prefixes(model_name)
        self.model = model or SentenceTransformer(model_name, device=device)
        if emb is not None and len(emb) == len(chunks):
            self.emb = emb  # precomputed index (fast startup on a CPU server)
        else:
            texts = [self.p_prefix + normalize(c["text"]) for c in chunks]
            self.emb = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                         show_progress_bar=True, convert_to_numpy=True)

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        return self.model.encode([self.q_prefix + normalize(q) for q in queries],
                                 normalize_embeddings=True, convert_to_numpy=True)

    def search(self, query: str, k: int = 5, laws: set[str] | None = None) -> list[dict]:
        q = self.encode_queries([query])[0]
        return _collapse(self.chunks, self.emb @ q, k, laws)

    def save_index(self, path: str | Path) -> None:
        np.save(path, self.emb)
