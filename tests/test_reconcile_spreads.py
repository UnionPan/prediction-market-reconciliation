"""Tests for inventory-aware spread adjustment (no orders, no PnL)."""
from __future__ import annotations

import pytest

from marketclip.reconcile.spreads import adjust_quote, adjust_book


def test_flat_inventory_is_symmetric():
    q = adjust_quote("t", fair=0.5, base_half_spread=0.02, inventory=0.0)
    assert q.reservation == pytest.approx(0.5)
    assert q.bid == pytest.approx(0.48)
    assert q.ask == pytest.approx(0.52)
    assert q.skew == pytest.approx(0.0)


def test_long_inventory_skews_down():
    q = adjust_quote("t", fair=0.5, base_half_spread=0.02, inventory=50.0,
                     inventory_limit=100.0, risk_aversion=1.0)
    assert q.skew < 0
    assert q.reservation < 0.5          # shifts down to shed the long
    assert q.ask < 0.52                 # ask more aggressive than the flat case


def test_short_inventory_skews_up():
    q = adjust_quote("t", fair=0.5, base_half_spread=0.02, inventory=-50.0)
    assert q.skew > 0
    assert q.reservation > 0.5


def test_coherence_penalty_widens_spread():
    narrow = adjust_quote("t", fair=0.5, base_half_spread=0.02, coherence_penalty=0.0)
    wide = adjust_quote("t", fair=0.5, base_half_spread=0.02, coherence_penalty=1.0)
    assert wide.spread > narrow.spread
    assert wide.half_spread == pytest.approx(0.04)


def test_quotes_stay_in_unit_interval():
    q = adjust_quote("t", fair=0.99, base_half_spread=0.05, inventory=-100.0)
    assert 0.0 <= q.bid <= q.ask <= 1.0


def test_adjust_book_bigger_repair_wider_spread():
    repaired = {"a": 0.40, "b": 0.40}
    observed = {"a": 0.41, "b": 0.60}   # b was repaired far (|0.4-0.6|=0.2)
    book = adjust_book(repaired, observed, base_half_spread=0.01, coherence_scale=1.0)
    assert book["b"].spread > book["a"].spread
