"""Weighted projection of an incoherent quote vector onto the feasible polytope.

Given observed midpoints `q` and a `ConstraintSystem`, find the nearest coherent
price vector `p*`:

    minimize   Σ_i w_i · d(p_i, q_i)          (d = squared error for L2, |·| for L1)
    subject to A_ub p <= b_ub,  A_eq p == b_eq,  lo <= p <= hi      (hard mode)

`w_i` is a per-node *trust* weight: liquid, tight-spread quotes get high weight so
the projection barely moves them, pushing the correction onto thin/unreliable
quotes. Edge/semantic confidence enters either by **gating** which relations are
compiled into the system (above a confidence threshold) or, in `mode="soft"`, by
scaling per-constraint slack penalties by their confidence.

Solvers
-------
- L2 objective  -> QP, solved with CLARABEL/OSQP.
- L1 objective  -> LP, solved with HiGHS (the "CVXPY/HiGHS" path).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import cvxpy as cp
import numpy as np

from .constraints import ConstraintSystem


@dataclass(frozen=True)
class ProjectionResult:
    p_star: np.ndarray
    q: np.ndarray
    distortion_l2: float       # ||p* - q||_2
    distortion_l1: float       # ||p* - q||_1
    max_shift: float           # max_i |p*_i - q_i|
    mean_shift: float
    objective: float
    solve_time_s: float
    status: str
    solver: str
    n_nodes: int
    n_constraints: int

    def to_dict(self) -> dict:
        return {
            "distortion_l2": self.distortion_l2,
            "distortion_l1": self.distortion_l1,
            "max_shift": self.max_shift,
            "mean_shift": self.mean_shift,
            "objective": self.objective,
            "solve_time_s": self.solve_time_s,
            "status": self.status,
            "solver": self.solver,
            "n_nodes": self.n_nodes,
            "n_constraints": self.n_constraints,
        }


def weights_vector(
    system: ConstraintSystem,
    weights: Optional[Mapping[str, float] | Sequence[float]] = None,
    default: float = 1.0,
) -> np.ndarray:
    """Align node trust weights to the system's column order."""
    n = system.n_nodes
    if weights is None:
        return np.ones(n)
    if isinstance(weights, Mapping):
        return np.array([float(weights.get(k, default)) for k in system.index.keys], dtype=float)
    w = np.asarray(weights, dtype=float).ravel()
    if w.shape[0] != n:
        raise ValueError(f"weights length {w.shape[0]} != n_nodes {n}")
    return w


def liquidity_reliability_weights(
    liquidity: Mapping[str, float],
    spread: Optional[Mapping[str, float]] = None,
    keys: Optional[Sequence[str]] = None,
    liq_scale: float = 1.0,
    spread_eps: float = 1e-3,
    floor: float = 0.05,
) -> dict[str, float]:
    """Node trust weights from liquidity and quote reliability.

    w = floor + liq_scale·log1p(liquidity) · reliability, where reliability rises
    as the bid/ask spread tightens: reliability = 1 / (spread + spread_eps),
    normalized to a max of 1 across the provided keys.
    """
    ks = list(keys) if keys is not None else list(liquidity.keys())
    rel = {}
    if spread:
        raw = {k: 1.0 / (max(spread.get(k, 0.0), 0.0) + spread_eps) for k in ks}
        mx = max(raw.values()) if raw else 1.0
        rel = {k: raw[k] / mx for k in ks}
    out = {}
    for k in ks:
        liq_term = liq_scale * np.log1p(max(liquidity.get(k, 0.0), 0.0))
        r = rel.get(k, 1.0)
        out[k] = float(floor + liq_term * r)
    return out


def project(
    q: np.ndarray | Mapping[str, float],
    system: ConstraintSystem,
    weights: Optional[Mapping[str, float] | Sequence[float]] = None,
    mode: str = "hard",
    objective: str = "l2",
    rho: float = 100.0,
    solver: Optional[str] = None,
    verbose: bool = False,
) -> ProjectionResult:
    """Project `q` onto the (hard or soft) feasible set.

    Parameters
    ----------
    q          : observed midpoints, as an aligned vector or {node: price} dict.
    weights    : per-node trust weights (dict/vector); None = uniform.
    mode       : "hard" (constraints enforced exactly) or "soft" (slack penalties
                 scaled by per-constraint confidence).
    objective  : "l2" (weighted squares -> QP) or "l1" (weighted abs -> LP/HiGHS).
    rho        : soft-mode penalty multiplier.
    solver     : override CVXPY solver name; defaults per objective.
    """
    qv = system.index.vector(q) if isinstance(q, Mapping) else np.asarray(q, dtype=float).ravel()
    n = system.n_nodes
    if qv.shape[0] != n:
        raise ValueError(f"q length {qv.shape[0]} != n_nodes {n}")
    w = weights_vector(system, weights)

    p = cp.Variable(n)
    diff = p - qv
    if objective == "l2":
        fit = cp.sum(cp.multiply(w, cp.square(diff)))
        default_solver = "CLARABEL"
    elif objective == "l1":
        fit = cp.sum(cp.multiply(w, cp.abs(diff)))
        default_solver = "HIGHS"
    else:
        raise ValueError("objective must be 'l2' or 'l1'")

    cons = [p >= system.lo, p <= system.hi]
    penalty = 0
    if mode == "hard":
        if system.n_ineq:
            cons.append(system.A_ub @ p <= system.b_ub)
        if system.n_eq:
            cons.append(system.A_eq @ p == system.b_eq)
    elif mode == "soft":
        if system.n_ineq:
            penalty = penalty + rho * (system.conf_ub @ cp.pos(system.A_ub @ p - system.b_ub))
        if system.n_eq:
            penalty = penalty + rho * (system.conf_eq @ cp.abs(system.A_eq @ p - system.b_eq))
    else:
        raise ValueError("mode must be 'hard' or 'soft'")

    prob = cp.Problem(cp.Minimize(fit + penalty), cons)
    chosen = solver or default_solver
    t0 = time.perf_counter()
    try:
        prob.solve(solver=chosen, verbose=verbose)
    except (cp.error.SolverError, KeyError):
        chosen = "CLARABEL" if objective == "l2" else "SCS"
        prob.solve(solver=chosen, verbose=verbose)
    solve_time = time.perf_counter() - t0

    p_star = np.asarray(p.value, dtype=float).ravel() if p.value is not None else qv.copy()
    p_star = np.clip(p_star, system.lo, system.hi)
    d = p_star - qv
    return ProjectionResult(
        p_star=p_star,
        q=qv,
        distortion_l2=float(np.linalg.norm(d, 2)),
        distortion_l1=float(np.linalg.norm(d, 1)),
        max_shift=float(np.abs(d).max()) if d.size else 0.0,
        mean_shift=float(np.abs(d).mean()) if d.size else 0.0,
        objective=float(prob.value) if prob.value is not None else float("nan"),
        solve_time_s=solve_time,
        status=str(prob.status),
        solver=chosen,
        n_nodes=n,
        n_constraints=system.n_ineq + system.n_eq,
    )
