"""Validation harness for semantic relation discovery.

Ground-truth labels are derived **structurally**, not subjectively: two markets in
the same negRisk event are genuinely mutually exclusive, so a candidate pair is
labeled `mutual_exclusion` iff both markets share a negRisk event, else `none`.
This yields a large, reproducible, honestly-labeled validation set for the
mutual-exclusion family without fabricating human judgments. (Implication /
composition lack structural ground truth and need human labels — `export_pairs`
writes a CSV/JSONL-able list for that.)

Metrics: precision / recall / F1 for the mutual-exclusion class, plus a
confidence-threshold sweep.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

from .relations.classify import classify_pair
from .relations.embed import CandidatePair, Embedder, candidate_pairs
from .relations.types import RelationType
from .schema import MarketView


def _gt_label(view_a: MarketView, view_b: MarketView) -> str:
    """Structural ground truth for a pair."""
    same_event = bool(view_a.event_id and view_a.event_id == view_b.event_id)
    neg = view_a.neg_risk or view_b.neg_risk
    if same_event and neg:
        return "mutual_exclusion"
    return "none"


def build_labeled_pairs(
    views: Sequence[MarketView],
    embedder: Optional[Embedder] = None,
    top_k: int = 10,
    min_similarity: float = 0.45,
) -> list[tuple[CandidatePair, str]]:
    """Generate candidate pairs and attach structural ground-truth labels."""
    by_id = {v.market_id: v for v in views}
    pairs = candidate_pairs(views, embedder=embedder, top_k=top_k,
                            min_similarity=min_similarity)
    out = []
    for p in pairs:
        va, vb = by_id.get(p.market_a), by_id.get(p.market_b)
        if va is None or vb is None:
            continue
        out.append((p, _gt_label(va, vb)))
    return out


def precision_recall_f1(tp: int, fp: int, fn: int) -> dict:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def evaluate_classifier(
    labeled: Sequence[tuple[CandidatePair, str]],
    views_by_id: dict[str, MarketView],
    positive: RelationType = RelationType.MUTUAL_EXCLUSION,
    min_confidence: float = 0.0,
    llm_fn: Optional[Callable] = None,
) -> dict:
    """P/R/F1 for the `positive` class at a given confidence gate."""
    pos = positive.value
    tp = fp = fn = tn = 0
    for pair, gt in labeled:
        c = classify_pair(pair, views_by_id.get(pair.market_a),
                          views_by_id.get(pair.market_b), llm_fn)
        pred = c.rtype.value if (c.rtype is not None and c.confidence >= min_confidence) else "none"
        gt_pos = (gt == pos)
        pred_pos = (pred == pos)
        if gt_pos and pred_pos:
            tp += 1
        elif pred_pos and not gt_pos:
            fp += 1
        elif gt_pos and not pred_pos:
            fn += 1
        else:
            tn += 1
    m = precision_recall_f1(tp, fp, fn)
    m["tn"] = tn
    m["n_pairs"] = len(labeled)
    m["min_confidence"] = min_confidence
    return m


def threshold_sweep(
    labeled: Sequence[tuple[CandidatePair, str]],
    views_by_id: dict[str, MarketView],
    thresholds: Sequence[float] = (0.0, 0.3, 0.5, 0.7, 0.9),
    positive: RelationType = RelationType.MUTUAL_EXCLUSION,
) -> list[dict]:
    return [evaluate_classifier(labeled, views_by_id, positive, t) for t in thresholds]


def export_pairs(labeled: Sequence[tuple[CandidatePair, str]]) -> list[dict]:
    """Flatten labeled pairs to dicts (for saving / human augmentation)."""
    rows = []
    for p, gt in labeled:
        rows.append({
            "market_a": p.market_a, "market_b": p.market_b,
            "text_a": p.text_a, "text_b": p.text_b,
            "similarity": round(p.similarity, 4),
            "structural_label": gt,
            "human_label": "",     # to be filled by a human for implication/composition
        })
    return rows
