"""Kalshi adapter tests (offline, fake API dicts) + cross-venue pipeline reuse."""
from __future__ import annotations

import pytest

from marketclip.reconcile.kalshi import KalshiClient, kalshi_event_groups
from marketclip.reconcile.relations.structural import structural_relations
from marketclip.reconcile.relations.types import RelationType
from marketclip.reconcile.constraints import system_from_relations
from marketclip.reconcile.feasibility import evaluate_violations
from marketclip.reconcile.pipeline import reconcile


def _market(ticker, event, yes_bid, yes_ask, title=""):
    return {"ticker": ticker, "event_ticker": event, "title": title or ticker,
            "yes_bid": yes_bid, "yes_ask": yes_ask, "last_price": (yes_bid + yes_ask) // 2,
            "status": "open", "volume": 1000}


def test_cents_to_probability_and_tokens():
    c = KalshiClient()
    mv = c.build_market_view(_market("T1", "E1", 40, 42), {"E1": {"title": "E", "me": True}})
    assert mv.yes_mid == pytest.approx(0.41)
    assert mv.neg_risk is True
    no = mv.token("No")
    assert no.quote.mid == pytest.approx(0.59)
    assert mv.token("Yes").quote.spread == pytest.approx(0.02)


def test_mutually_exclusive_event_becomes_exhaustive():
    c = KalshiClient()
    me_map = {"E1": {"title": "Race", "me": True}}
    views = [c.build_market_view(_market(f"T{i}", "E1", b, b + 2), me_map)
             for i, b in enumerate([48, 38, 28])]   # yes mids ~0.49,0.39,0.29 -> sum 1.17
    rels = structural_relations(views, kalshi_event_groups(views))
    assert any(r.rtype is RelationType.EXHAUSTIVE for r in rels)


def test_kalshi_pipeline_reconciles_incoherent_partition():
    c = KalshiClient()
    me_map = {"E1": {"title": "Race", "me": True}}
    views = [c.build_market_view(_market(f"T{i}", "E1", b, b + 2), me_map)
             for i, b in enumerate([48, 38, 28])]
    rels = structural_relations(views, kalshi_event_groups(views))
    observed = {t.token_id: t.quote.mid for v in views for t in v.tokens}
    sysm = system_from_relations(rels)
    before = evaluate_violations(sysm, sysm.index.vector(observed))
    assert before.total_magnitude > 0.1
    out = reconcile(observed, rels, regime="global")
    after = evaluate_violations(sysm, sysm.index.vector(out.p_star))
    assert after.total_magnitude < 1e-6


def test_non_me_event_has_no_partition_constraint():
    c = KalshiClient()
    me_map = {"E1": {"title": "E", "me": False}}
    views = [c.build_market_view(_market(f"T{i}", "E1", 50, 52), me_map) for i in range(3)]
    rels = structural_relations(views, kalshi_event_groups(views))
    assert not any(r.rtype is RelationType.EXHAUSTIVE for r in rels)
