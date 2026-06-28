"""Evaluation metrics for reconciliation.

- constraint-violation count / magnitude (via feasibility.evaluate_violations)
- executable arbitrage gap (midpoint vs. spread-adjusted)
- price distortion introduced by the projection
- recovery error vs. a known true price vector (synthetic / resolved)
- Brier score + reliability-diagram calibration bins for resolved markets
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np

from .constraints import ConstraintSystem


def executable_arbitrage_gap(
    system: ConstraintSystem,
    p: np.ndarray,
    spread: Optional[Mapping[str, float]] = None,
) -> dict:
    """Risk-free profit implied by joint incoherence.

    Each violated constraint is a tradable edge worth its violation magnitude per
    unit (sell an over-priced exhaustive set, buy an under-priced one, etc.). The
    midpoint gap ignores transaction cost; the executable gap subtracts the spread
    that must be crossed on the constraint's member tokens.
    """
    res_ub = system.residual_ub(p)              # >0 => violated "<="
    res_eq = system.residual_eq(p)              # !=0 => violated "=="
    viol_ub = np.maximum(0.0, res_ub)
    viol_eq = np.abs(res_eq)
    mid_gap = float(viol_ub.sum() + viol_eq.sum())

    exec_gap = 0.0
    if spread is not None:
        ub_c = [c for c in system.constraints if c.op == "<="]
        eq_c = [c for c in system.constraints if c.op == "=="]
        for i, c in enumerate(ub_c):
            cost = sum(spread.get(k, 0.0) for k, _ in c.coeffs)
            exec_gap += max(0.0, viol_ub[i] - cost)
        for i, c in enumerate(eq_c):
            cost = sum(spread.get(k, 0.0) for k, _ in c.coeffs)
            exec_gap += max(0.0, viol_eq[i] - cost)
    else:
        exec_gap = mid_gap

    return {
        "arb_gap_mid": mid_gap,
        "arb_gap_exec": float(exec_gap),
        "n_arb_edges": int((viol_ub > 1e-9).sum() + (viol_eq > 1e-9).sum()),
    }


def price_distortion(p_star: np.ndarray, observed: np.ndarray) -> dict:
    d = np.asarray(p_star, float).ravel() - np.asarray(observed, float).ravel()
    return {
        "distortion_l2": float(np.linalg.norm(d, 2)),
        "distortion_l1": float(np.linalg.norm(d, 1)),
        "distortion_mean_abs": float(np.abs(d).mean()) if d.size else 0.0,
        "distortion_max": float(np.abs(d).max()) if d.size else 0.0,
    }


def recovery_error(
    estimate: Mapping[str, float],
    truth: Mapping[str, float],
) -> dict:
    """Distance between an estimated price map and the true price map."""
    keys = [k for k in truth if k in estimate]
    e = np.array([estimate[k] for k in keys])
    t = np.array([truth[k] for k in keys])
    d = e - t
    return {
        "recovery_l2": float(np.linalg.norm(d, 2)),
        "recovery_l1": float(np.linalg.norm(d, 1)),
        "recovery_mean_abs": float(np.abs(d).mean()) if d.size else 0.0,
        "recovery_max": float(np.abs(d).max()) if d.size else 0.0,
        "n": len(keys),
    }


def brier_score(preds: Sequence[float], outcomes: Sequence[int]) -> float:
    """Mean squared error of probabilistic predictions vs. binary outcomes."""
    p = np.asarray(preds, float)
    y = np.asarray(outcomes, float)
    if p.size == 0:
        return float("nan")
    return float(np.mean((p - y) ** 2))


def calibration_bins(
    preds: Sequence[float],
    outcomes: Sequence[int],
    n_bins: int = 10,
) -> dict:
    """Reliability-diagram bins + expected calibration error (ECE)."""
    p = np.asarray(preds, float)
    y = np.asarray(outcomes, float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    n = len(p)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins.append({"lo": float(lo), "hi": float(hi), "count": 0,
                         "mean_pred": None, "frac_pos": None})
            continue
        mean_pred = float(p[mask].mean())
        frac_pos = float(y[mask].mean())
        ece += (cnt / n) * abs(mean_pred - frac_pos)
        bins.append({"lo": float(lo), "hi": float(hi), "count": cnt,
                     "mean_pred": mean_pred, "frac_pos": frac_pos})
    return {"bins": bins, "ece": float(ece), "n": n}
