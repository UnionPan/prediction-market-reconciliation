"""Compile relations into a sparse linear constraint system over a node index.

A `ConstraintSystem` packages the polytope
    { p : A_ub p <= b_ub,  A_eq p == b_eq,  lo <= p <= hi }
together with per-constraint confidences and the node index that maps each
outcome-token key to a column of `p`. Feasibility checks and the projection QP
both consume this object.

Pure numpy/scipy — no torch, no network.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import numpy as np
import scipy.sparse as sp

from .relations.types import LinearConstraint, Relation, RelationType


class NodeIndex:
    """Bijective, insertion-ordered map node_key <-> column index."""

    def __init__(self, keys: Iterable[str] = ()):
        self._keys: list[str] = []
        self._pos: dict[str, int] = {}
        for k in keys:
            self.add(k)

    def add(self, key: str) -> int:
        if key not in self._pos:
            self._pos[key] = len(self._keys)
            self._keys.append(key)
        return self._pos[key]

    def update(self, keys: Iterable[str]) -> "NodeIndex":
        for k in keys:
            self.add(k)
        return self

    def col(self, key: str) -> int:
        return self._pos[key]

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(self._keys)

    def __contains__(self, key: str) -> bool:
        return key in self._pos

    def __len__(self) -> int:
        return len(self._keys)

    def vector(self, prices: dict[str, float], default: float = 0.5) -> np.ndarray:
        """Pack a {node: price} dict into an aligned column vector."""
        return np.array([prices.get(k, default) for k in self._keys], dtype=float)

    def to_dict(self, vec: Sequence[float]) -> dict[str, float]:
        """Unpack an aligned vector back to a {node: price} dict."""
        return {k: float(vec[i]) for i, k in enumerate(self._keys)}


# --------------------------------------------------------------------------- #
# relation -> linear constraints
# --------------------------------------------------------------------------- #
def relation_to_constraints(rel: Relation) -> list[LinearConstraint]:
    """Compile one relation into its affine constraint(s)."""
    m = rel.members
    src = f"{rel.rtype.value}:{','.join(m)}"
    conf = rel.confidence
    if rel.rtype is RelationType.COMPLEMENT:
        return [LinearConstraint(((m[0], 1.0), (m[1], 1.0)), "==", 1.0, conf, src)]
    if rel.rtype is RelationType.MUTUAL_EXCLUSION:
        return [LinearConstraint(tuple((k, 1.0) for k in m), "<=", 1.0, conf, src)]
    if rel.rtype is RelationType.EXHAUSTIVE:
        return [LinearConstraint(tuple((k, 1.0) for k in m), "==", 1.0, conf, src)]
    if rel.rtype is RelationType.IMPLICATION:
        # p_src - p_dst <= 0
        return [LinearConstraint(((m[0], 1.0), (m[1], -1.0)), "<=", 0.0, conf, src)]
    if rel.rtype is RelationType.COMPOSITION:
        coeffs = ((m[0], 1.0),) + tuple((c, -1.0) for c in m[1:])
        return [LinearConstraint(coeffs, "==", 0.0, conf, src)]
    raise ValueError(f"unhandled relation type {rel.rtype}")


def build_constraints(relations: Iterable[Relation]) -> list[LinearConstraint]:
    out: list[LinearConstraint] = []
    for rel in relations:
        out.extend(relation_to_constraints(rel))
    return out


@dataclass(frozen=True)
class ConstraintSystem:
    index: NodeIndex
    A_ub: sp.csr_matrix          # (m_ub, n)
    b_ub: np.ndarray             # (m_ub,)
    conf_ub: np.ndarray          # (m_ub,)
    A_eq: sp.csr_matrix          # (m_eq, n)
    b_eq: np.ndarray             # (m_eq,)
    conf_eq: np.ndarray          # (m_eq,)
    constraints: tuple[LinearConstraint, ...] = field(default_factory=tuple)
    lo: float = 0.0
    hi: float = 1.0

    @property
    def n_nodes(self) -> int:
        return len(self.index)

    @property
    def n_ineq(self) -> int:
        return self.A_ub.shape[0]

    @property
    def n_eq(self) -> int:
        return self.A_eq.shape[0]

    def residual_ub(self, p: np.ndarray) -> np.ndarray:
        """A_ub p - b_ub  (positive entries are violations)."""
        if self.n_ineq == 0:
            return np.zeros(0)
        return np.asarray(self.A_ub @ p).ravel() - self.b_ub

    def residual_eq(self, p: np.ndarray) -> np.ndarray:
        """A_eq p - b_eq  (nonzero entries are violations)."""
        if self.n_eq == 0:
            return np.zeros(0)
        return np.asarray(self.A_eq @ p).ravel() - self.b_eq


def assemble(
    constraints: Sequence[LinearConstraint],
    index: Optional[NodeIndex] = None,
    lo: float = 0.0,
    hi: float = 1.0,
) -> ConstraintSystem:
    """Assemble affine constraints into sparse A_ub/A_eq matrices.

    If `index` is None a fresh NodeIndex is built from the constraints' nodes
    (insertion-ordered). Nodes referenced by constraints are always added so the
    matrices are well defined.
    """
    idx = index if index is not None else NodeIndex()
    for c in constraints:
        idx.update(c.nodes)
    n = len(idx)

    ub_rows: list[tuple[int, int, float]] = []
    ub_b: list[float] = []
    ub_conf: list[float] = []
    eq_rows: list[tuple[int, int, float]] = []
    eq_b: list[float] = []
    eq_conf: list[float] = []

    for c in constraints:
        if c.op == "<=":
            r = len(ub_b)
            for k, coef in c.coeffs:
                ub_rows.append((r, idx.col(k), coef))
            ub_b.append(c.rhs)
            ub_conf.append(c.confidence)
        else:  # "=="
            r = len(eq_b)
            for k, coef in c.coeffs:
                eq_rows.append((r, idx.col(k), coef))
            eq_b.append(c.rhs)
            eq_conf.append(c.confidence)

    def _mat(rows: list[tuple[int, int, float]], m: int) -> sp.csr_matrix:
        if m == 0:
            return sp.csr_matrix((0, n))
        data = np.array([v for _, _, v in rows], dtype=float)
        ri = np.array([r for r, _, _ in rows], dtype=int)
        ci = np.array([cc for _, cc, _ in rows], dtype=int)
        return sp.coo_matrix((data, (ri, ci)), shape=(m, n)).tocsr()

    return ConstraintSystem(
        index=idx,
        A_ub=_mat(ub_rows, len(ub_b)),
        b_ub=np.array(ub_b, dtype=float),
        conf_ub=np.array(ub_conf, dtype=float),
        A_eq=_mat(eq_rows, len(eq_b)),
        b_eq=np.array(eq_b, dtype=float),
        conf_eq=np.array(eq_conf, dtype=float),
        constraints=tuple(constraints),
        lo=lo,
        hi=hi,
    )


def system_from_relations(
    relations: Iterable[Relation],
    index: Optional[NodeIndex] = None,
    lo: float = 0.0,
    hi: float = 1.0,
) -> ConstraintSystem:
    """Convenience: relations -> compiled ConstraintSystem."""
    return assemble(build_constraints(relations), index=index, lo=lo, hi=hi)
