"""Feasibility + violation analysis for a quote vector against a constraint system.

Two distinct questions:

1. **Polytope consistency** — is the constraint set itself satisfiable? An empty
   polytope means the *relations* are mutually contradictory (e.g. an implication
   cycle), independent of any quotes. Solved as an LP feasibility problem.

2. **Quote violation** — does the observed midpoint vector `q` satisfy the
   constraints, and if not, by how much? This is the incoherence we reconcile.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog

from .constraints import ConstraintSystem


@dataclass(frozen=True)
class ViolationReport:
    n_violations: int          # # constraints violated beyond tol
    total_magnitude: float     # Σ violation magnitudes (L1)
    max_violation: float       # worst single violation
    l2_magnitude: float        # sqrt(Σ violation²)
    n_constraints: int
    details: tuple[dict, ...] = field(default_factory=tuple)

    @property
    def is_coherent(self) -> bool:
        return self.n_violations == 0

    def to_dict(self) -> dict:
        return {
            "n_violations": self.n_violations,
            "total_magnitude": self.total_magnitude,
            "max_violation": self.max_violation,
            "l2_magnitude": self.l2_magnitude,
            "n_constraints": self.n_constraints,
        }


def evaluate_violations(
    system: ConstraintSystem,
    p: np.ndarray,
    tol: float = 1e-9,
    with_details: bool = False,
) -> ViolationReport:
    """Measure how far a price vector violates the constraints.

    For "<=" rows the violation is max(0, A_ub p - b_ub); for "==" rows it is
    |A_eq p - b_eq|.
    """
    p = np.asarray(p, dtype=float).ravel()
    res_ub = system.residual_ub(p)
    res_eq = system.residual_eq(p)
    viol_ub = np.maximum(0.0, res_ub)
    viol_eq = np.abs(res_eq)
    all_viol = np.concatenate([viol_ub, viol_eq]) if (len(viol_ub) + len(viol_eq)) else np.zeros(0)

    n_viol = int(np.sum(all_viol > tol))
    total = float(np.sum(all_viol))
    mx = float(all_viol.max()) if all_viol.size else 0.0
    l2 = float(np.sqrt(np.sum(all_viol ** 2)))

    details: tuple[dict, ...] = ()
    if with_details:
        d = []
        for i, c in enumerate(_ub_constraints(system)):
            d.append({"source": c.source, "op": "<=", "violation": float(viol_ub[i])})
        for i, c in enumerate(_eq_constraints(system)):
            d.append({"source": c.source, "op": "==", "violation": float(viol_eq[i])})
        details = tuple(d)

    return ViolationReport(
        n_violations=n_viol,
        total_magnitude=total,
        max_violation=mx,
        l2_magnitude=l2,
        n_constraints=system.n_ineq + system.n_eq,
        details=details,
    )


def _ub_constraints(system: ConstraintSystem):
    return [c for c in system.constraints if c.op == "<="]


def _eq_constraints(system: ConstraintSystem):
    return [c for c in system.constraints if c.op == "=="]


@dataclass(frozen=True)
class FeasibilityResult:
    feasible: bool
    status: str
    point: np.ndarray | None = None  # a witness point inside the polytope, if feasible

    def to_dict(self) -> dict:
        return {"feasible": self.feasible, "status": self.status}


def is_feasible_polytope(system: ConstraintSystem, tol: float = 1e-7) -> FeasibilityResult:
    """Test whether the polytope {A_ub p <= b_ub, A_eq p == b_eq, lo<=p<=hi} is non-empty.

    Uses an LP with a zero objective; HiGHS returns a feasible vertex if one exists.
    """
    n = system.n_nodes
    if n == 0:
        return FeasibilityResult(True, "trivial-empty-index", np.zeros(0))
    c = np.zeros(n)
    A_ub = system.A_ub if system.n_ineq else None
    b_ub = system.b_ub if system.n_ineq else None
    A_eq = system.A_eq if system.n_eq else None
    b_eq = system.b_eq if system.n_eq else None
    bounds = [(system.lo, system.hi)] * n
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if res.success:
        return FeasibilityResult(True, res.message, np.asarray(res.x, dtype=float))
    return FeasibilityResult(False, res.message, None)
