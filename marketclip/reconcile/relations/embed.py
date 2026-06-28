"""Embedding-based candidate-pair generation.

Embeds each market's text view, builds a nearest-neighbour index, and retrieves
the top-k most similar markets per query as *candidate* related pairs (later
classified into relation families). Candidates are pruned by a cosine-similarity
floor.

The heavy deps (sentence-transformers, faiss) are imported lazily and are fully
optional: pass any `encoder` callable `list[str] -> np.ndarray` (used by tests
with a tiny deterministic encoder) and the index falls back to brute-force numpy
cosine when faiss is absent.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

from ..schema import MarketView

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def market_text(view: MarketView, max_chars: int = 400) -> str:
    """Compact semantic view of a market for embedding."""
    parts = []
    if view.question:
        parts.append(view.question.strip())
    if view.category:
        parts.append(f"Category: {view.category.strip()}")
    if view.event_title:
        parts.append(f"Event: {view.event_title.strip()}")
    if view.tags:
        parts.append("Tags: " + ", ".join(t for t in view.tags[:6] if t))
    return " | ".join(parts)[:max_chars]


class Embedder:
    """Lazy wrapper around a sentence-transformer (or any encoder callable)."""

    def __init__(self, model_name: str = DEFAULT_MODEL, encoder: Optional[Callable] = None):
        self.model_name = model_name
        self._encoder = encoder
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if self._encoder is not None:
            emb = np.asarray(self._encoder(list(texts)), dtype=np.float32)
        else:
            emb = np.asarray(self._load().encode(list(texts), show_progress_bar=False),
                             dtype=np.float32)
        # L2-normalize so inner product == cosine similarity
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return emb / norms


class NeighborIndex:
    """Cosine-similarity kNN over normalized embeddings (faiss if available)."""

    def __init__(self, embeddings: np.ndarray):
        self.embeddings = np.ascontiguousarray(embeddings.astype(np.float32))
        self._faiss = None
        try:
            import faiss
            self._faiss = faiss.IndexFlatIP(self.embeddings.shape[1])
            self._faiss.add(self.embeddings)
        except Exception:
            self._faiss = None  # brute-force fallback

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        q = np.ascontiguousarray(queries.astype(np.float32))
        k = min(k, self.embeddings.shape[0])
        if self._faiss is not None:
            sims, idxs = self._faiss.search(q, k)
            return sims, idxs
        # numpy brute force
        scores = q @ self.embeddings.T                      # [Nq, N]
        idxs = np.argsort(-scores, axis=1)[:, :k]
        sims = np.take_along_axis(scores, idxs, axis=1)
        return sims, idxs


@dataclass(frozen=True)
class CandidatePair:
    market_a: str
    market_b: str
    node_a: str        # YES token id of market_a
    node_b: str        # YES token id of market_b
    similarity: float
    text_a: str = ""
    text_b: str = ""


def candidate_pairs(
    views: Sequence[MarketView],
    embedder: Optional[Embedder] = None,
    top_k: int = 10,
    min_similarity: float = 0.45,
    same_event_only: bool = False,
    cross_event_only: bool = False,
) -> list[CandidatePair]:
    """Generate de-duplicated candidate related pairs via kNN retrieval.

    `same_event_only` keeps only intra-event neighbours (dense within partitions);
    `cross_event_only` keeps only inter-event neighbours (for discovering
    implications/compositions across events).
    """
    views = [v for v in views if v.yes_node]
    if len(views) < 2:
        return []
    embedder = embedder or Embedder()
    texts = [market_text(v) for v in views]
    emb = embedder.encode(texts)
    index = NeighborIndex(emb)
    sims, idxs = index.search(emb, top_k + 1)   # +1: self is the top hit

    seen: set[tuple[str, str]] = set()
    out: list[CandidatePair] = []
    for i, v in enumerate(views):
        for sim, j in zip(sims[i], idxs[i]):
            j = int(j)
            if j == i or sim < min_similarity:
                continue
            w = views[j]
            same_ev = bool(v.event_id and w.event_id and v.event_id == w.event_id)
            if same_event_only and not same_ev:
                continue
            if cross_event_only and same_ev:
                continue
            key = tuple(sorted((v.market_id, w.market_id)))
            if key in seen:
                continue
            seen.add(key)
            out.append(CandidatePair(
                market_a=v.market_id, market_b=w.market_id,
                node_a=v.yes_node, node_b=w.yes_node,
                similarity=float(sim), text_a=texts[i], text_b=texts[j],
            ))
    return out
