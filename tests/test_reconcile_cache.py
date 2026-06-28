"""Integration test for the quote-cache path (no network).

Builds MarketViews shaped like real Polymarket records (a negRisk event whose YES
mids are deliberately incoherent), round-trips them through the jsonl cache, then
derives structural relations and reconciles — exercising the full offline path
from cached API records to repaired midpoints.
"""
from __future__ import annotations

from marketclip.reconcile.schema import EventGroup, MarketView, OutcomeToken, Quote
from marketclip.reconcile.quote_cache import (
    read_events,
    read_views,
    write_events,
    write_views,
)
from marketclip.reconcile.relations.structural import structural_relations
from marketclip.reconcile.constraints import system_from_relations
from marketclip.reconcile.feasibility import evaluate_violations
from marketclip.reconcile.pipeline import reconcile


def _event_market(mid, yes_tok, no_tok, p_yes, event_id, spread=0.01):
    return MarketView(
        market_id=mid, condition_id=f"c-{mid}", question=f"Will {mid}?",
        event_id=event_id, event_title="Test Partition", neg_risk=True,
        tokens=(
            OutcomeToken(yes_tok, "Yes", Quote(yes_tok, mid=p_yes, spread=spread)),
            OutcomeToken(no_tok, "No", Quote(no_tok, mid=1 - p_yes, spread=spread)),
        ),
        liquidity=50000.0,
    )


def _make_incoherent_views():
    # three-way partition whose YES mids sum to 1.2 (incoherent by +0.2)
    return [
        _event_market("m1", "y1", "n1", 0.5, "e1"),
        _event_market("m2", "y2", "n2", 0.4, "e1"),
        _event_market("m3", "y3", "n3", 0.3, "e1"),
    ]


def test_cache_roundtrip_views_and_events(tmp_path):
    views = _make_incoherent_views()
    events = {"e1": EventGroup("e1", "Test Partition", True, ("m1", "m2", "m3"))}
    vpath = tmp_path / "quotes.jsonl"
    epath = tmp_path / "events.jsonl"
    assert write_views(views, vpath) == 3
    assert write_events(events, epath) == 1

    loaded = list(read_views(vpath))
    assert loaded == views
    loaded_events = read_events(epath)
    assert loaded_events["e1"].market_ids == ("m1", "m2", "m3")


def test_cached_records_reconcile(tmp_path):
    views = _make_incoherent_views()
    events = {"e1": EventGroup("e1", "Test Partition", True, ("m1", "m2", "m3"))}
    vpath = tmp_path / "quotes.jsonl"
    epath = tmp_path / "events.jsonl"
    write_views(views, vpath)
    write_events(events, epath)

    views2 = list(read_views(vpath))
    events2 = read_events(epath)
    rels = structural_relations(views2, events2, exhaustive_min_coverage=0.9)
    types = {r.rtype.value for r in rels}
    assert "complement" in types and "exhaustive" in types

    observed = {t.token_id: t.quote.mid for v in views2 for t in v.tokens}
    sysm = system_from_relations(rels)
    before = evaluate_violations(sysm, sysm.index.vector(observed))
    assert before.total_magnitude > 0.1   # the planted +0.2 incoherence

    out = reconcile(observed, rels, regime="global")
    after = evaluate_violations(sysm, sysm.index.vector(out.p_star))
    assert after.total_magnitude < 1e-6
    # the three YES mids now sum to 1 (a coherent partition)
    s = out.p_star["y1"] + out.p_star["y2"] + out.p_star["y3"]
    assert abs(s - 1.0) < 1e-3


def test_local_equals_global_on_single_event(tmp_path):
    views = _make_incoherent_views()
    write_views(views, tmp_path / "quotes.jsonl")
    views2 = list(read_views(tmp_path / "quotes.jsonl"))
    rels = structural_relations(views2)
    observed = {t.token_id: t.quote.mid for v in views2 for t in v.tokens}
    g = reconcile(observed, rels, regime="global").p_star
    lo = reconcile(observed, rels, regime="local").p_star
    for k in observed:
        assert abs(g[k] - lo[k]) < 1e-3
