"""Reusable experiment drivers (importable, so tests and the CLI share them).

Honest evaluation principle: constraint violations and arbitrage are always
measured against the **true** relation set (ground-truth coherence). The
reconciler may *use* a possibly-noisy discovered relation set (true + false
edges) — that is what we are studying.
"""
from __future__ import annotations

import statistics
from typing import Optional, Sequence

import numpy as np

from .constraints import system_from_relations
from .feasibility import evaluate_violations
from .metrics import executable_arbitrage_gap, price_distortion, recovery_error
from .pipeline import reconcile
from .projection import liquidity_reliability_weights
from .relations.types import Relation
from .synthetic import SyntheticScenario, add_false_relations, make_scenario


def evaluate_scenario(
    scenario: SyntheticScenario,
    regime: str,
    used_relations: Optional[Sequence[Relation]] = None,
    use_liquidity_weights: bool = True,
    min_confidence: float = 0.0,
    objective: str = "l2",
    mode: str = "hard",
) -> dict:
    """Reconcile one scenario and score it against ground truth."""
    true_rels = scenario.relations
    used = list(used_relations) if used_relations is not None else list(true_rels)

    eval_system = system_from_relations(true_rels)
    obs_vec = eval_system.index.vector(scenario.observed)

    weights = None
    if use_liquidity_weights:
        weights = liquidity_reliability_weights(
            scenario.liquidity, scenario.spread, keys=scenario.nodes
        )

    outcome = reconcile(
        scenario.observed, used, regime=regime, weights=weights,
        min_confidence=min_confidence, objective=objective, mode=mode,
    )
    star_vec = eval_system.index.vector(outcome.p_star)

    before = evaluate_violations(eval_system, obs_vec)
    after = evaluate_violations(eval_system, star_vec)
    arb_before = executable_arbitrage_gap(eval_system, obs_vec, scenario.spread)
    arb_after = executable_arbitrage_gap(eval_system, star_vec, scenario.spread)
    dist = price_distortion(star_vec, obs_vec)
    rec_obs = recovery_error(scenario.observed, scenario.true_prices)
    rec_star = recovery_error(outcome.p_star, scenario.true_prices)

    return {
        "regime": regime,
        "n_nodes": scenario.meta["n_nodes"],
        "viol_before": before.total_magnitude,
        "viol_after": after.total_magnitude,
        "n_viol_before": before.n_violations,
        "n_viol_after": after.n_violations,
        "arb_before_mid": arb_before["arb_gap_mid"],
        "arb_after_mid": arb_after["arb_gap_mid"],
        "arb_before_exec": arb_before["arb_gap_exec"],
        "arb_after_exec": arb_after["arb_gap_exec"],
        "distortion_l2": dist["distortion_l2"],
        "distortion_max": dist["distortion_max"],
        "recovery_obs_l2": rec_obs["recovery_l2"],
        "recovery_star_l2": rec_star["recovery_l2"],
        "recovery_improvement": rec_obs["recovery_l2"] - rec_star["recovery_l2"],
        "solve_times": outcome.solve_times,
        "total_solve_time": outcome.total_solve_time,
        "n_components": outcome.n_components,
    }


def _agg(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "p50": None, "p95": None, "max": None}
    s = sorted(values)
    return {
        "mean": float(statistics.fmean(values)),
        "p50": float(np.percentile(s, 50)),
        "p95": float(np.percentile(s, 95)),
        "max": float(max(values)),
    }


def run_regime_comparison(
    seeds: Sequence[int],
    use_liquidity_weights: bool = True,
    objective: str = "l2",
    **scenario_kwargs,
) -> dict:
    """Compare independent / local / global across many seeded scenarios."""
    regimes = ["independent", "local", "global"]
    rows: dict[str, list[dict]] = {r: [] for r in regimes}
    for s in seeds:
        sc = make_scenario(seed=s, **scenario_kwargs)
        for r in regimes:
            rows[r].append(evaluate_scenario(
                sc, r, use_liquidity_weights=use_liquidity_weights, objective=objective
            ))
    summary = {}
    for r in regimes:
        rs = rows[r]
        all_solve = [t for row in rs for t in row["solve_times"]]
        summary[r] = {
            "viol_after": _agg([x["viol_after"] for x in rs]),
            "arb_after_mid": _agg([x["arb_after_mid"] for x in rs]),
            "arb_after_exec": _agg([x["arb_after_exec"] for x in rs]),
            "distortion_l2": _agg([x["distortion_l2"] for x in rs]),
            "recovery_star_l2": _agg([x["recovery_star_l2"] for x in rs]),
            "recovery_improvement": _agg([x["recovery_improvement"] for x in rs]),
            "solve_latency_s": _agg(all_solve),
        }
    # baseline incoherence (same for all regimes; read from independent rows)
    base = rows["independent"]
    summary["_baseline"] = {
        "viol_before": _agg([x["viol_before"] for x in base]),
        "arb_before_mid": _agg([x["arb_before_mid"] for x in base]),
        "arb_before_exec": _agg([x["arb_before_exec"] for x in base]),
        "recovery_obs_l2": _agg([x["recovery_obs_l2"] for x in base]),
        "n_seeds": len(seeds),
    }
    return summary


def run_density_scaling(
    sizes: Sequence[int],
    seeds_per_size: int = 5,
    regime: str = "global",
) -> list[dict]:
    """Solver latency, memory, and violation as the planted graph grows."""
    import tracemalloc
    out = []
    for g in sizes:
        rows = []
        peaks_kb = []
        for s in range(seeds_per_size):
            sc = make_scenario(seed=1000 + s, n_exhaustive_groups=g,
                               n_implications=g, n_compositions=max(1, g // 2),
                               n_complement_pairs=g)
            tracemalloc.start()
            rows.append(evaluate_scenario(sc, regime))
            _cur, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peaks_kb.append(peak / 1024.0)
        all_solve = [t for row in rows for t in row["solve_times"]]
        out.append({
            "n_groups": g,
            "n_nodes": _agg([x["n_nodes"] for x in rows])["mean"],
            "latency_s": _agg(all_solve),
            "peak_mem_kb": _agg(peaks_kb),
            "viol_after": _agg([x["viol_after"] for x in rows])["mean"],
        })
    return out


def run_false_edge_ablation(
    seeds: Sequence[int],
    n_false_values: Sequence[int],
    min_confidence: float = 0.0,
    false_confidence: float = 0.6,
) -> list[dict]:
    """Effect of injecting false relation edges on recovery + distortion.

    With `min_confidence` above `false_confidence`, false edges should be gated
    out and recovery preserved.
    """
    out = []
    for nf in n_false_values:
        rows = []
        for s in seeds:
            sc = make_scenario(seed=s)
            used = add_false_relations(sc, nf, confidence=false_confidence, seed=500 + s)
            rows.append(evaluate_scenario(sc, "global", used_relations=used,
                                          min_confidence=min_confidence))
        out.append({
            "n_false": nf,
            "min_confidence": min_confidence,
            "recovery_star_l2": _agg([x["recovery_star_l2"] for x in rows]),
            "distortion_l2": _agg([x["distortion_l2"] for x in rows]),
            "viol_after": _agg([x["viol_after"] for x in rows]),
        })
    return out


def run_threshold_ablation(
    seeds: Sequence[int],
    thresholds: Sequence[float],
    n_false: int = 6,
    false_confidence: float = 0.6,
) -> list[dict]:
    """Sweep the confidence gate with false edges present at `false_confidence`."""
    out = []
    for thr in thresholds:
        rows = []
        for s in seeds:
            sc = make_scenario(seed=s)
            used = add_false_relations(sc, n_false, confidence=false_confidence, seed=700 + s)
            rows.append(evaluate_scenario(sc, "global", used_relations=used,
                                          min_confidence=thr))
        out.append({
            "min_confidence": thr,
            "recovery_star_l2": _agg([x["recovery_star_l2"] for x in rows]),
            "distortion_l2": _agg([x["distortion_l2"] for x in rows]),
        })
    return out


def run_liquidity_weight_ablation(seeds: Sequence[int]) -> dict:
    """Compare uniform vs liquidity/reliability node weights on recovery."""
    out = {}
    for label, flag in [("uniform", False), ("liquidity_reliability", True)]:
        rows = [evaluate_scenario(make_scenario(seed=s), "global",
                                  use_liquidity_weights=flag) for s in seeds]
        out[label] = {
            "recovery_star_l2": _agg([x["recovery_star_l2"] for x in rows]),
            "distortion_l2": _agg([x["distortion_l2"] for x in rows]),
        }
    return out
