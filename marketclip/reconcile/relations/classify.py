"""Classify candidate market pairs into relation families with a confidence.

A default interpretable **heuristic** classifier scores each candidate pair into
{mutual-exclusion, implication, composition, none} from cheap lexical/numeric
features plus the embedding similarity. An optional `llm_fn` hook lets an LLM
provide labels instead — but, per the project's safety stance, semantic labels
(heuristic or LLM) carry `Provenance.SEMANTIC` and a confidence in [0,1] and only
become hard constraints after confidence gating + validation. They are never
trusted blindly.

Heuristic cues
--------------
- **mutual exclusion**: near-identical templates with a swapped entity (high
  similarity, high-but-not-perfect token overlap) — "Will <A> win?" vs "Will <B>
  win?". The strongest real source of mutual exclusion is structural (same
  negRisk event); this catches semantically-obvious alternatives.
- **implication**: same subject with an ordered threshold or nested deadline —
  ">$150k" ⟹ ">$100k"; "by June 30" ⟹ "by Dec 31".
- **composition**: left to structural/LLM (low heuristic confidence).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Optional

from ..schema import MarketView
from .embed import CandidatePair
from .types import Provenance, Relation, RelationType

_WORD = re.compile(r"[a-z0-9$%.]+")
_NUM = re.compile(r"\$?\s*(\d[\d,]*\.?\d*)\s*(k|m|bn|b|thousand|million|billion|%)?", re.I)
_MULT = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6,
         "b": 1e9, "bn": 1e9, "billion": 1e9}
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_STOP = {"will", "the", "a", "an", "of", "to", "in", "on", "by", "be", "is", "are",
         "for", "and", "or", "at", "this", "that", "category", "event", "tags"}


def _tokens(s: str) -> set[str]:
    return {w for w in _WORD.findall(s.lower()) if w not in _STOP and len(w) > 1}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _numbers(s: str) -> list[float]:
    out = []
    for m in _NUM.finditer(s.lower()):
        try:
            v = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        unit = (m.group(2) or "").lower()
        if unit == "%":
            v = v / 100.0
        elif unit in _MULT:
            v *= _MULT[unit]
        out.append(v)
    return out


def _deadline(s: str) -> Optional[int]:
    """Rough month-of-year deadline if the text mentions one (for nesting cues)."""
    s = s.lower()
    for name, idx in _MONTHS.items():
        if name in s:
            return idx
    return None


@dataclass(frozen=True)
class Classification:
    rtype: Optional[RelationType]
    confidence: float
    rationale: str
    features: dict = field(default_factory=dict)

    def to_relation(self, node_a: str, node_b: str) -> Optional[Relation]:
        if self.rtype is None:
            return None
        # implication is directional (a ⟹ b); others are symmetric pairs
        members = (node_a, node_b)
        return Relation(self.rtype, members, Provenance.SEMANTIC,
                        round(self.confidence, 4), self.rationale)


def _heuristic(pair: CandidatePair,
               view_a: Optional[MarketView],
               view_b: Optional[MarketView]) -> Classification:
    ta, tb = pair.text_a, pair.text_b
    toks_a, toks_b = _tokens(ta), _tokens(tb)
    jac = _jaccard(toks_a, toks_b)
    sim = pair.similarity
    same_cat = bool(view_a and view_b and view_a.category and view_a.category == view_b.category)
    feats = {"similarity": sim, "jaccard": jac, "same_category": same_cat}

    # ---- implication: same subject, ordered threshold or nested deadline ----
    na, nb = _numbers(ta), _numbers(tb)
    da, db = _deadline(ta), _deadline(tb)
    if jac >= 0.5 and na and nb and max(na) != max(nb):
        # ">X" with larger X implies ">smaller X" on the same subject
        conf = min(0.85, 0.4 + 0.5 * jac)
        feats["num_a"], feats["num_b"] = max(na), max(nb)
        return Classification(RelationType.IMPLICATION, conf,
                              f"threshold-order sim={sim:.2f} jac={jac:.2f}", feats)
    if jac >= 0.5 and da and db and da != db:
        conf = min(0.8, 0.35 + 0.5 * jac)
        feats["deadline_a"], feats["deadline_b"] = da, db
        return Classification(RelationType.IMPLICATION, conf,
                              f"deadline-nesting sim={sim:.2f} jac={jac:.2f}", feats)

    # ---- mutual exclusion: same template, swapped entity ----
    # Confidence is calibrated to rise with similarity so it spans a usable range
    # (≈0.4 at the detection floor up to ≈0.95 for near-identical templates),
    # making the confidence gate a meaningful control.
    def _me_conf(s: float, bonus: float) -> float:
        return float(min(0.95, max(0.30, 0.35 + 1.5 * (s - 0.6) + bonus)))

    if sim >= 0.62 and 0.30 <= jac <= 0.95 and same_cat:
        return Classification(RelationType.MUTUAL_EXCLUSION, _me_conf(sim, 0.10),
                              f"alt-entity sim={sim:.2f} jac={jac:.2f} same_cat", feats)
    if sim >= 0.72 and 0.30 <= jac <= 0.95:
        return Classification(RelationType.MUTUAL_EXCLUSION, _me_conf(sim, 0.0),
                              f"alt-entity sim={sim:.2f} jac={jac:.2f}", feats)

    return Classification(None, 0.0, f"unrelated sim={sim:.2f} jac={jac:.2f}", feats)


def classify_pair(
    pair: CandidatePair,
    view_a: Optional[MarketView] = None,
    view_b: Optional[MarketView] = None,
    llm_fn: Optional[Callable[[str, str], tuple[str, float, str]]] = None,
) -> Classification:
    """Classify one candidate pair. If `llm_fn` is given it is used (returns
    (rtype_str, confidence, rationale)); otherwise the heuristic runs."""
    if llm_fn is not None:
        rtype_str, conf, why = llm_fn(pair.text_a, pair.text_b)
        rtype = None
        if rtype_str and rtype_str.lower() not in ("none", "unrelated"):
            rtype = RelationType(rtype_str.lower())
        return Classification(rtype, float(conf), f"llm:{why}",
                              {"similarity": pair.similarity})
    return _heuristic(pair, view_a, view_b)


def classify_candidates(
    pairs: list[CandidatePair],
    views_by_id: Optional[dict[str, MarketView]] = None,
    llm_fn: Optional[Callable] = None,
    min_confidence: float = 0.0,
) -> list[tuple[CandidatePair, Classification]]:
    """Classify a batch; keep pairs whose confidence >= min_confidence and rtype set."""
    views_by_id = views_by_id or {}
    out = []
    for p in pairs:
        c = classify_pair(p, views_by_id.get(p.market_a), views_by_id.get(p.market_b), llm_fn)
        if c.rtype is not None and c.confidence >= min_confidence:
            out.append((p, c))
    return out
