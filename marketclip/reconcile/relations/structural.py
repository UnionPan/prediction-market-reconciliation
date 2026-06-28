"""Structural relations derived directly from Polymarket metadata.

These are *trusted* (provenance=STRUCTURAL, confidence=1.0) because they come from
the exchange's own market/event structure, not from a language model:

  * **complement** — every binary market's YES + NO tokens sum to 1.
  * **exhaustive / mutual-exclusion** — a `negRisk` event groups markets whose
    YES outcomes partition the outcome space (exactly one resolves YES). With
    full coverage of the event's markets we emit EXHAUSTIVE (Σ == 1); with
    partial coverage we fall back to the weaker MUTUAL_EXCLUSION (Σ <= 1).

Nodes are keyed by `token_id`. See `marketclip.reconcile.schema`.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping, Optional

from ..schema import EventGroup, MarketView
from .types import Provenance, Relation, RelationType


def complement_relations(markets: Iterable[MarketView]) -> list[Relation]:
    """One COMPLEMENT per binary market that exposes both a YES and a NO token."""
    out: list[Relation] = []
    for m in markets:
        yes = m.token("Yes")
        no = m.token("No")
        if yes is not None and no is not None and yes.token_id != no.token_id:
            out.append(Relation(
                RelationType.COMPLEMENT, (yes.token_id, no.token_id),
                Provenance.STRUCTURAL, 1.0, f"market:{m.market_id}",
            ))
    return out


def event_relations(
    markets: Iterable[MarketView],
    events: Optional[Mapping[str, EventGroup]] = None,
    exhaustive_min_coverage: float = 0.9,
) -> list[Relation]:
    """Relations among the YES tokens of markets sharing a negRisk event.

    `events` (event_id -> EventGroup) supplies the full member count for coverage;
    without it, coverage is assumed complete for present markets.
    """
    by_event: dict[str, list[MarketView]] = defaultdict(list)
    neg_risk_flag: dict[str, bool] = {}
    for m in markets:
        if not m.event_id:
            continue
        by_event[m.event_id].append(m)
        neg_risk_flag[m.event_id] = neg_risk_flag.get(m.event_id, False) or m.neg_risk

    out: list[Relation] = []
    for event_id, members in by_event.items():
        is_neg = neg_risk_flag.get(event_id, False)
        if events and event_id in events:
            is_neg = is_neg or events[event_id].neg_risk
        if not is_neg:
            continue
        yes_nodes = [m.yes_node for m in members if m.yes_node]
        # de-duplicate while preserving order
        yes_nodes = list(dict.fromkeys(yes_nodes))
        if len(yes_nodes) < 2:
            continue

        total = len(events[event_id].market_ids) if (events and event_id in events) else len(members)
        coverage = len(members) / total if total else 1.0
        title = (events[event_id].title if (events and event_id in events) else "") or event_id

        if coverage >= exhaustive_min_coverage:
            rtype = RelationType.EXHAUSTIVE
            note = f"event:{event_id}:{title}:exhaustive(cov={coverage:.2f})"
        else:
            rtype = RelationType.MUTUAL_EXCLUSION
            note = f"event:{event_id}:{title}:mutex(cov={coverage:.2f})"
        out.append(Relation(rtype, tuple(yes_nodes), Provenance.STRUCTURAL, 1.0, note))
    return out


def structural_relations(
    markets: Iterable[MarketView],
    events: Optional[Mapping[str, EventGroup]] = None,
    exhaustive_min_coverage: float = 0.9,
    include_complement: bool = True,
) -> list[Relation]:
    """All structural relations: complements + event groupings."""
    markets = list(markets)
    rels: list[Relation] = []
    if include_complement:
        rels.extend(complement_relations(markets))
    rels.extend(event_relations(markets, events, exhaustive_min_coverage))
    return rels
