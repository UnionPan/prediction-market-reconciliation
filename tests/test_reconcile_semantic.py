"""Semantic relation discovery tests with a deterministic fake encoder.

A bag-of-words encoder stands in for the sentence-transformer so these tests are
fast, offline, and deterministic (no model download, no faiss requirement).
"""
from __future__ import annotations

import numpy as np

from marketclip.reconcile.schema import MarketView, OutcomeToken, Quote
from marketclip.reconcile.relations.embed import Embedder, candidate_pairs, CandidatePair
from marketclip.reconcile.relations.classify import classify_pair
from marketclip.reconcile.relations.types import RelationType
from marketclip.reconcile.semantic_eval import (
    build_labeled_pairs,
    evaluate_classifier,
    threshold_sweep,
)


def fake_encoder(texts):
    """Bag-of-words vectors so texts sharing words are cosine-close."""
    vocab = sorted({w for t in texts for w in t.lower().split()})
    idx = {w: i for i, w in enumerate(vocab)}
    M = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in t.lower().split():
            M[i, idx[w]] += 1.0
    return M


def _mkt(mid, question, event_id, neg_risk=True, category="Sports"):
    y, n = f"y-{mid}", f"n-{mid}"
    return MarketView(
        market_id=mid, condition_id=f"c-{mid}", question=question,
        category=category, event_id=event_id, event_title=f"Event {event_id}",
        neg_risk=neg_risk,
        tokens=(OutcomeToken(y, "Yes", Quote(y, mid=0.3, spread=0.01)),
                OutcomeToken(n, "No", Quote(n, mid=0.7, spread=0.01))),
        liquidity=10000.0,
    )


def _race_views():
    # two mutually-exclusive races + an unrelated market
    a = [_mkt(f"a{i}", f"Will {name} win the Champions League final", "E1")
         for i, name in enumerate(["Alice", "Bob", "Carol", "Dan"])]
    b = [_mkt(f"b{i}", f"Will {name} win the National Marathon race", "E2")
         for i, name in enumerate(["Eve", "Frank", "Grace", "Heidi"])]
    other = [_mkt("z0", "Will it rain in Seattle tomorrow", "E3", neg_risk=False,
                  category="Weather")]
    return a + b + other


def test_embedder_normalizes_rows():
    emb = Embedder(encoder=fake_encoder).encode(["alpha beta", "beta gamma"])
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0)


def test_candidate_pairs_retrieves_same_event_neighbors():
    views = _race_views()
    pairs = candidate_pairs(views, embedder=Embedder(encoder=fake_encoder),
                            top_k=6, min_similarity=0.3)
    # at least one intra-event (E1) pair retrieved
    by_id = {v.market_id: v for v in views}
    same_ev = [p for p in pairs
               if by_id[p.market_a].event_id == by_id[p.market_b].event_id]
    assert len(same_ev) >= 3


def test_classifier_detects_mutual_exclusion():
    p = CandidatePair("a0", "a1", "y-a0", "y-a1", similarity=0.9,
                      text_a="Will Alice win the Champions League",
                      text_b="Will Bob win the Champions League")
    va = _mkt("a0", "Will Alice win the Champions League", "E1")
    vb = _mkt("a1", "Will Bob win the Champions League", "E1")
    c = classify_pair(p, va, vb)
    assert c.rtype is RelationType.MUTUAL_EXCLUSION
    assert 0.0 < c.confidence <= 1.0


def test_classifier_detects_threshold_implication():
    p = CandidatePair("x", "y", "yx", "yy", similarity=0.85,
                      text_a="Will Bitcoin close above $150k in 2026",
                      text_b="Will Bitcoin close above $100k in 2026")
    c = classify_pair(p)
    assert c.rtype is RelationType.IMPLICATION
    assert c.confidence > 0.0


def test_llm_hook_overrides_heuristic():
    p = CandidatePair("x", "y", "yx", "yy", similarity=0.9, text_a="foo", text_b="bar")
    c = classify_pair(p, llm_fn=lambda a, b: ("implication", 0.77, "because"))
    assert c.rtype is RelationType.IMPLICATION
    assert c.confidence == 0.77


def test_evaluate_classifier_recovers_structural_mutual_exclusion():
    views = _race_views()
    by_id = {v.market_id: v for v in views}
    labeled = build_labeled_pairs(views, embedder=Embedder(encoder=fake_encoder),
                                  top_k=8, min_similarity=0.3)
    # ground truth has some mutual-exclusion positives
    n_pos = sum(1 for _, gt in labeled if gt == "mutual_exclusion")
    assert n_pos >= 3
    m = evaluate_classifier(labeled, by_id)
    assert m["recall"] > 0.5          # recovers most same-event pairs
    assert m["f1"] > 0.4


def test_threshold_sweep_structure():
    views = _race_views()
    by_id = {v.market_id: v for v in views}
    labeled = build_labeled_pairs(views, embedder=Embedder(encoder=fake_encoder),
                                  top_k=8, min_similarity=0.3)
    sweep = threshold_sweep(labeled, by_id, thresholds=(0.0, 0.5, 0.9))
    assert len(sweep) == 3
    # raising the gate never increases recall
    recalls = [s["recall"] for s in sweep]
    assert recalls[0] >= recalls[-1]
