"""Tests for the quote schema + structural relation extraction."""
from __future__ import annotations

from marketclip.reconcile.schema import EventGroup, MarketView, OutcomeToken, Quote
from marketclip.reconcile.relations.types import RelationType, Provenance
from marketclip.reconcile.relations.structural import (
    complement_relations,
    event_relations,
    structural_relations,
)


def _binary_market(mid: str, yes_tok: str, no_tok: str, p_yes: float,
                   event_id=None, neg_risk=False, spread=0.01) -> MarketView:
    return MarketView(
        market_id=mid,
        condition_id=f"cond-{mid}",
        question=f"Will {mid} happen?",
        event_id=event_id,
        neg_risk=neg_risk,
        tokens=(
            OutcomeToken(yes_tok, "Yes", Quote(yes_tok, mid=p_yes, spread=spread)),
            OutcomeToken(no_tok, "No", Quote(no_tok, mid=1 - p_yes, spread=spread)),
        ),
        liquidity=10000.0,
    )


def test_marketview_json_roundtrip():
    m = _binary_market("m1", "yes1", "no1", 0.6, event_id="e1", neg_risk=True)
    m2 = MarketView.from_json(m.to_json())
    assert m2 == m
    assert m2.yes_node == "yes1"
    assert m2.yes_mid == 0.6


def test_complement_relation_per_market():
    markets = [
        _binary_market("m1", "y1", "n1", 0.6),
        _binary_market("m2", "y2", "n2", 0.3),
    ]
    rels = complement_relations(markets)
    assert len(rels) == 2
    assert all(r.rtype is RelationType.COMPLEMENT for r in rels)
    assert all(r.provenance is Provenance.STRUCTURAL and r.confidence == 1.0 for r in rels)
    assert set(rels[0].members) == {"y1", "n1"}


def test_negrisk_event_full_coverage_is_exhaustive():
    markets = [
        _binary_market("m1", "y1", "n1", 0.5, event_id="e1", neg_risk=True),
        _binary_market("m2", "y2", "n2", 0.3, event_id="e1", neg_risk=True),
        _binary_market("m3", "y3", "n3", 0.2, event_id="e1", neg_risk=True),
    ]
    rels = event_relations(markets)
    ev = [r for r in rels if r.rtype is RelationType.EXHAUSTIVE]
    assert len(ev) == 1
    assert set(ev[0].members) == {"y1", "y2", "y3"}


def test_negrisk_event_partial_coverage_is_mutex():
    markets = [
        _binary_market("m1", "y1", "n1", 0.5, event_id="e1", neg_risk=True),
        _binary_market("m2", "y2", "n2", 0.3, event_id="e1", neg_risk=True),
    ]
    events = {"e1": EventGroup("e1", "Big Event", True, ("m1", "m2", "m3", "m4", "m5"))}
    rels = event_relations(markets, events, exhaustive_min_coverage=0.9)
    mx = [r for r in rels if r.rtype is RelationType.MUTUAL_EXCLUSION]
    assert len(mx) == 1
    assert set(mx[0].members) == {"y1", "y2"}


def test_non_negrisk_event_has_no_event_relation():
    markets = [
        _binary_market("m1", "y1", "n1", 0.5, event_id="e1", neg_risk=False),
        _binary_market("m2", "y2", "n2", 0.3, event_id="e1", neg_risk=False),
    ]
    assert event_relations(markets) == []


def test_structural_relations_combines_both():
    markets = [
        _binary_market("m1", "y1", "n1", 0.5, event_id="e1", neg_risk=True),
        _binary_market("m2", "y2", "n2", 0.3, event_id="e1", neg_risk=True),
    ]
    rels = structural_relations(markets)
    types = {r.rtype for r in rels}
    assert RelationType.COMPLEMENT in types
    assert RelationType.EXHAUSTIVE in types
