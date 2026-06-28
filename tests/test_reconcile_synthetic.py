"""Deterministic tests for synthetic scenarios + the reconciliation regimes.

Proves the planted graph is coherent, that mispricing makes it incoherent, that
reconciliation reduces violations and recovers the true prices, and that
confidence gating defends against false relation edges.
"""
from __future__ import annotations

import pytest

from marketclip.reconcile.constraints import system_from_relations
from marketclip.reconcile.feasibility import evaluate_violations
from marketclip.reconcile.synthetic import make_scenario, add_false_relations
from marketclip.reconcile.experiments import (
    evaluate_scenario,
    run_regime_comparison,
)


def _viol(scenario, prices):
    sysm = system_from_relations(scenario.relations)
    return evaluate_violations(sysm, sysm.index.vector(prices)).total_magnitude


def test_true_prices_are_coherent():
    sc = make_scenario(seed=0)
    assert _viol(sc, sc.true_prices) < 1e-6


def test_observed_is_incoherent():
    sc = make_scenario(seed=0, mispricing_sigma=0.05)
    assert _viol(sc, sc.observed) > 0.05


def test_global_reconciliation_removes_violations():
    sc = make_scenario(seed=1)
    res = evaluate_scenario(sc, "global")
    assert res["viol_before"] > 0.05
    assert res["viol_after"] < 1e-3


def test_reconciliation_recovers_true_prices():
    # averaged over seeds to avoid a single unlucky draw
    improved = 0
    for s in range(8):
        sc = make_scenario(seed=s)
        res = evaluate_scenario(sc, "global")
        if res["recovery_star_l2"] < res["recovery_obs_l2"]:
            improved += 1
    assert improved >= 7   # reconciliation moves prices toward truth in nearly all


def test_local_and_global_both_feasible():
    sc = make_scenario(seed=2)
    g = evaluate_scenario(sc, "global")
    lo = evaluate_scenario(sc, "local")
    assert g["viol_after"] < 1e-3
    assert lo["viol_after"] < 1e-3


def test_false_edges_hurt_and_gating_defends():
    obs_used_worse = []
    obs_gated_better = []
    for s in range(8):
        sc = make_scenario(seed=s)
        used = add_false_relations(sc, n_false=8, confidence=0.6, seed=500 + s)
        ungated = evaluate_scenario(sc, "global", used_relations=used, min_confidence=0.0)
        gated = evaluate_scenario(sc, "global", used_relations=used, min_confidence=0.9)
        obs_used_worse.append(ungated["recovery_star_l2"])
        obs_gated_better.append(gated["recovery_star_l2"])
    # gating out the false (conf 0.6) edges yields better mean recovery
    assert sum(obs_gated_better) < sum(obs_used_worse)


def test_regime_comparison_structure():
    summary = run_regime_comparison(seeds=range(4))
    assert set(summary) >= {"independent", "local", "global", "_baseline"}
    # global must reduce violations far below the baseline
    assert summary["global"]["viol_after"]["mean"] < summary["_baseline"]["viol_before"]["mean"]
    # independent regime leaves quotes untouched -> zero distortion
    assert summary["independent"]["distortion_l2"]["mean"] == pytest.approx(0.0, abs=1e-9)
