"""Deterministic tests for historical replay + calibration (no network)."""
from __future__ import annotations

from marketclip.reconcile.replay import (
    ReplayMarket,
    calibration_compare,
    read_replay,
    replay_event_timeseries,
    write_replay,
)


def _market(mid, yes_tok, event_id, outcome, base_price):
    # a flat history at base_price (10 daily points)
    hist = tuple((1_700_000_000 + i * 86400, base_price) for i in range(10))
    return ReplayMarket(mid, yes_tok, event_id, f"Event {event_id}", outcome, hist)


def _incoherent_event():
    # 3-way partition; raw mids sum to 1.2 (incoherent); winner is m0
    return [
        _market("m0", "y0", "E1", 1, 0.5),
        _market("m1", "y1", "E1", 0, 0.4),
        _market("m2", "y2", "E1", 0, 0.3),
    ]


def test_price_interpolation():
    import pytest
    m = ReplayMarket("m", "y", "E", "", 1, ((100, 0.2), (200, 0.8)))
    assert m.price_at(150) == pytest.approx(0.5)
    assert m.price_at_fraction(0.0) == pytest.approx(0.2)
    assert m.price_at_fraction(1.0) == pytest.approx(0.8)


def test_replay_roundtrip(tmp_path):
    ms = _incoherent_event()
    p = tmp_path / "replay.jsonl"
    assert write_replay(ms, p) == 3
    loaded = list(read_replay(p))
    assert loaded == ms


def test_replay_timeseries_reduces_violation():
    ms = _incoherent_event()
    res = replay_event_timeseries(ms, grid=12)
    assert res["n_steps"] == 12
    assert res["viol_before_mean"] > 0.15        # raw sum 1.2 -> 0.2 violation
    assert res["viol_after_mean"] < 1e-6         # reconciled to a coherent partition


def test_calibration_compare_structure_and_coherence():
    ms = _incoherent_event()
    out = calibration_compare(ms, fraction=0.5, n_bins=5)
    assert out["n_predictions"] == 3 and out["n_events"] == 1
    assert 0.0 <= out["raw"]["brier"] <= 1.0
    assert 0.0 <= out["reconciled"]["brier"] <= 1.0
    assert out["reconciled"]["calibration"]["n"] == 3


def test_calibration_reconciled_predictions_sum_to_one():
    from marketclip.reconcile.constraints import system_from_relations
    from marketclip.reconcile.projection import project
    from marketclip.reconcile.relations.types import Relation, RelationType, Provenance
    ms = _incoherent_event()
    obs = {m.yes_token: m.price_at_fraction(0.5) for m in ms}
    sysm = system_from_relations([Relation(RelationType.EXHAUSTIVE,
                                           tuple(m.yes_token for m in ms),
                                           Provenance.STRUCTURAL, 1.0)])
    rec = sysm.index.to_dict(project(obs, sysm).p_star)
    assert abs(sum(rec.values()) - 1.0) < 1e-3
