"""Relation data model: the typed dependency families between market outcomes.

A *node* is one outcome token, identified by an opaque string key (its `token_id`
in production, or any string in synthetic graphs). Its decision variable is the
token's midpoint price = implied probability in [0, 1].

A `Relation` is a typed logical dependency over a tuple of node keys. Each
relation compiles to one or more `LinearConstraint`s on the price vector (the
compilation itself lives in `marketclip.reconcile.constraints` so this module
stays a pure, dependency-free data model).

Linear encodings
----------------
| RelationType        | members                | linear constraint(s)                |
|---------------------|------------------------|-------------------------------------|
| COMPLEMENT          | (yes, no)              | p_yes + p_no == 1                   |
| MUTUAL_EXCLUSION    | (a, b, ... )           | Σ p_i <= 1                          |
| EXHAUSTIVE          | (a, b, ... )           | Σ p_i == 1   (partition / negRisk)  |
| IMPLICATION         | (src, dst)             | p_src - p_dst <= 0   (src ⟹ dst)    |
| COMPOSITION         | (parent, c1, c2, ...)  | p_parent - Σ p_child == 0           |
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class RelationType(str, Enum):
    COMPLEMENT = "complement"               # within-market YES + NO == 1
    MUTUAL_EXCLUSION = "mutual_exclusion"   # at most one resolves YES: Σ <= 1
    EXHAUSTIVE = "exhaustive"               # exactly one resolves YES: Σ == 1
    IMPLICATION = "implication"             # members[0] YES ⟹ members[1] YES
    COMPOSITION = "composition"             # members[0] == Σ members[1:]


class Provenance(str, Enum):
    STRUCTURAL = "structural"   # derived from API: complement, event/negRisk grouping
    SEMANTIC = "semantic"       # embedding retrieval + classifier/LLM
    SYNTHETIC = "synthetic"     # planted (synthetic experiments / tests)
    MANUAL = "manual"           # hand-labeled validation set


# arity rules: (min_members, exact) — exact=True means len(members) must equal min
_ARITY = {
    RelationType.COMPLEMENT: (2, True),
    RelationType.MUTUAL_EXCLUSION: (2, False),
    RelationType.EXHAUSTIVE: (2, False),
    RelationType.IMPLICATION: (2, True),
    RelationType.COMPOSITION: (2, False),  # parent + >=1 child
}


@dataclass(frozen=True)
class Relation:
    """A typed logical dependency over outcome-token node keys.

    Attributes
    ----------
    rtype       : the dependency family.
    members     : ordered node keys. Order matters for IMPLICATION (src, dst)
                  and COMPOSITION (parent, children...).
    provenance  : where the relation came from (trust tiering).
    confidence  : in [0, 1]. Structural relations are typically 1.0.
    note        : free-form provenance detail (e.g. event id, classifier rationale).
    """
    rtype: RelationType
    members: tuple[str, ...]
    provenance: Provenance = Provenance.STRUCTURAL
    confidence: float = 1.0
    note: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.members, tuple):
            object.__setattr__(self, "members", tuple(self.members))
        min_n, exact = _ARITY[self.rtype]
        n = len(self.members)
        if exact and n != min_n:
            raise ValueError(f"{self.rtype.value} needs exactly {min_n} members, got {n}")
        if not exact and n < min_n:
            raise ValueError(f"{self.rtype.value} needs >= {min_n} members, got {n}")
        if len(set(self.members)) != n:
            raise ValueError(f"{self.rtype.value} has duplicate members: {self.members}")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence must be in [0,1], got {self.confidence}")

    @property
    def nodes(self) -> tuple[str, ...]:
        """Distinct node keys this relation touches."""
        return self.members

    @property
    def is_equality(self) -> bool:
        return self.rtype in (RelationType.COMPLEMENT, RelationType.EXHAUSTIVE, RelationType.COMPOSITION)

    def to_dict(self) -> dict:
        return {
            "rtype": self.rtype.value,
            "members": list(self.members),
            "provenance": self.provenance.value,
            "confidence": self.confidence,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Relation":
        return cls(
            rtype=RelationType(d["rtype"]),
            members=tuple(d["members"]),
            provenance=Provenance(d.get("provenance", "structural")),
            confidence=float(d.get("confidence", 1.0)),
            note=d.get("note", ""),
        )


@dataclass(frozen=True)
class LinearConstraint:
    """A single affine constraint `Σ coeff_i · p_node_i  (op)  rhs`.

    `op` is "<=" or "==". `coeffs` maps node key -> coefficient. `confidence`
    propagates from the source relation (used to weight soft-constraint penalties
    and to gate hard-constraint membership).
    """
    coeffs: tuple[tuple[str, float], ...]
    op: str
    rhs: float
    confidence: float = 1.0
    source: str = ""

    def __post_init__(self) -> None:
        if self.op not in ("<=", "=="):
            raise ValueError(f"op must be '<=' or '==', got {self.op!r}")
        if not isinstance(self.coeffs, tuple):
            object.__setattr__(self, "coeffs", tuple(self.coeffs))

    @property
    def nodes(self) -> tuple[str, ...]:
        return tuple(k for k, _ in self.coeffs)

    def lhs_value(self, prices: dict[str, float]) -> float:
        """Evaluate Σ coeff·p at the given price assignment."""
        return sum(c * prices[k] for k, c in self.coeffs)

    def violation(self, prices: dict[str, float]) -> float:
        """Signed violation magnitude (>= 0). 0 means satisfied within the affine sense.

        For "<=": max(0, lhs - rhs). For "==": |lhs - rhs|.
        """
        lhs = self.lhs_value(prices)
        if self.op == "<=":
            return max(0.0, lhs - self.rhs)
        return abs(lhs - self.rhs)
