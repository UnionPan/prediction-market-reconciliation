"""Deterministic tests for the reconciliation core: relation compilation,
constraint assembly, feasibility, and weighted projection behavior.

Each relation family is proven to (a) compile to the right linear constraint and
(b) drive the projection to the expected coherent point. No network / no torch.
"""
from __future__ import annotations

import numpy as np
import pytest

from marketclip.reconcile.relations.types import (
    LinearConstraint,
    Provenance,
    Relation,
    RelationType,
)
from marketclip.reconcile.constraints import (
    NodeIndex,
    assemble,
    relation_to_constraints,
    system_from_relations,
)
from marketclip.reconcile.feasibility import (
    evaluate_violations,
    is_feasible_polytope,
)
from marketclip.reconcile.projection import project, liquidity_reliability_weights

TOL = 1e-4


# --------------------------------------------------------------------------- #
# Relation data model
# --------------------------------------------------------------------------- #
def test_relation_arity_validation():
    with pytest.raises(ValueError):
        Relation(RelationType.IMPLICATION, ("a", "b", "c"))   # exact arity 2
    with pytest.raises(ValueError):
        Relation(RelationType.MUTUAL_EXCLUSION, ("a",))        # needs >= 2
    with pytest.raises(ValueError):
        Relation(RelationType.COMPLEMENT, ("a", "a"))          # duplicate members
    with pytest.raises(ValueError):
        Relation(RelationType.EXHAUSTIVE, ("a", "b"), confidence=1.5)


def test_relation_roundtrip_dict():
    r = Relation(RelationType.IMPLICATION, ("a", "b"), Provenance.SEMANTIC, 0.83, "note")
    assert Relation.from_dict(r.to_dict()) == r


# --------------------------------------------------------------------------- #
# relation -> linear constraint
# --------------------------------------------------------------------------- #
def test_complement_constraint():
    (c,) = relation_to_constraints(Relation(RelationType.COMPLEMENT, ("y", "n")))
    assert c.op == "==" and c.rhs == 1.0
    assert dict(c.coeffs) == {"y": 1.0, "n": 1.0}


def test_mutual_exclusion_constraint():
    (c,) = relation_to_constraints(Relation(RelationType.MUTUAL_EXCLUSION, ("a", "b", "c")))
    assert c.op == "<=" and c.rhs == 1.0
    assert dict(c.coeffs) == {"a": 1.0, "b": 1.0, "c": 1.0}


def test_exhaustive_constraint():
    (c,) = relation_to_constraints(Relation(RelationType.EXHAUSTIVE, ("a", "b", "c")))
    assert c.op == "==" and c.rhs == 1.0


def test_implication_constraint():
    (c,) = relation_to_constraints(Relation(RelationType.IMPLICATION, ("a", "b")))
    assert c.op == "<=" and c.rhs == 0.0
    assert dict(c.coeffs) == {"a": 1.0, "b": -1.0}


def test_composition_constraint():
    (c,) = relation_to_constraints(Relation(RelationType.COMPOSITION, ("p", "c1", "c2")))
    assert c.op == "==" and c.rhs == 0.0
    assert dict(c.coeffs) == {"p": 1.0, "c1": -1.0, "c2": -1.0}


# --------------------------------------------------------------------------- #
# NodeIndex + assembly + residuals
# --------------------------------------------------------------------------- #
def test_node_index_roundtrip():
    idx = NodeIndex(["a", "b", "c"])
    v = idx.vector({"a": 0.1, "b": 0.2, "c": 0.3})
    assert np.allclose(v, [0.1, 0.2, 0.3])
    assert idx.to_dict(v) == {"a": 0.1, "b": 0.2, "c": 0.3}


def test_assemble_residuals_match_manual():
    rels = [
        Relation(RelationType.MUTUAL_EXCLUSION, ("a", "b")),
        Relation(RelationType.EXHAUSTIVE, ("a", "b", "c")),
    ]
    sys = system_from_relations(rels)
    p = sys.index.vector({"a": 0.7, "b": 0.6, "c": 0.2})
    # ineq a+b-1 = 0.3 ; eq a+b+c-1 = 0.5
    assert np.allclose(sys.residual_ub(p), [0.3])
    assert np.allclose(sys.residual_eq(p), [0.5])


# --------------------------------------------------------------------------- #
# Violations + feasibility
# --------------------------------------------------------------------------- #
def test_violation_report_counts_and_magnitude():
    sys = system_from_relations([
        Relation(RelationType.MUTUAL_EXCLUSION, ("a", "b")),
        Relation(RelationType.EXHAUSTIVE, ("a", "b", "c")),
    ])
    p = sys.index.vector({"a": 0.7, "b": 0.6, "c": 0.2})
    rep = evaluate_violations(sys, p)
    assert rep.n_violations == 2
    assert rep.total_magnitude == pytest.approx(0.8, abs=TOL)   # 0.3 + 0.5
    assert rep.max_violation == pytest.approx(0.5, abs=TOL)


def test_coherent_vector_has_zero_violations():
    sys = system_from_relations([Relation(RelationType.EXHAUSTIVE, ("a", "b", "c"))])
    p = sys.index.vector({"a": 1 / 3, "b": 1 / 3, "c": 1 / 3})
    rep = evaluate_violations(sys, p)
    assert rep.is_coherent


def test_feasible_and_infeasible_polytopes():
    consistent = system_from_relations([Relation(RelationType.EXHAUSTIVE, ("a", "b", "c"))])
    assert is_feasible_polytope(consistent).feasible

    # a == 1 and a == 0 cannot both hold -> empty polytope
    contradiction = assemble([
        LinearConstraint((("a", 1.0),), "==", 1.0),
        LinearConstraint((("a", 1.0),), "==", 0.0),
    ])
    assert not is_feasible_polytope(contradiction).feasible


# --------------------------------------------------------------------------- #
# Projection behavior, per relation family
# --------------------------------------------------------------------------- #
def test_projection_leaves_coherent_quotes_untouched():
    sys = system_from_relations([Relation(RelationType.EXHAUSTIVE, ("a", "b", "c"))])
    q = {"a": 0.2, "b": 0.3, "c": 0.5}
    res = project(q, sys)
    assert res.status in ("optimal", "optimal_inaccurate")
    assert res.distortion_l2 == pytest.approx(0.0, abs=TOL)


def test_projection_mutual_exclusion_symmetric():
    sys = system_from_relations([Relation(RelationType.MUTUAL_EXCLUSION, ("a", "b"))])
    res = project({"a": 0.7, "b": 0.6}, sys)
    p = sys.index.to_dict(res.p_star)
    assert p["a"] + p["b"] == pytest.approx(1.0, abs=1e-3)
    assert p["a"] == pytest.approx(0.55, abs=1e-2)
    assert p["b"] == pytest.approx(0.45, abs=1e-2)


def test_projection_weights_push_correction_onto_untrusted_node():
    sys = system_from_relations([Relation(RelationType.MUTUAL_EXCLUSION, ("a", "b"))])
    # a is highly trusted (liquid/tight) -> it should barely move; b absorbs it.
    res = project({"a": 0.7, "b": 0.6}, sys, weights={"a": 100.0, "b": 1.0})
    p = sys.index.to_dict(res.p_star)
    assert abs(p["a"] - 0.7) < abs(p["b"] - 0.6)
    assert p["a"] == pytest.approx(0.7, abs=2e-2)


def test_projection_implication():
    sys = system_from_relations([Relation(RelationType.IMPLICATION, ("a", "b"))])
    res = project({"a": 0.6, "b": 0.4}, sys)   # violates p_a <= p_b
    p = sys.index.to_dict(res.p_star)
    assert p["a"] <= p["b"] + 1e-3
    assert p["a"] == pytest.approx(0.5, abs=1e-2)
    assert p["b"] == pytest.approx(0.5, abs=1e-2)


def test_projection_exhaustive_normalizes():
    sys = system_from_relations([Relation(RelationType.EXHAUSTIVE, ("a", "b", "c"))])
    res = project({"a": 0.5, "b": 0.5, "c": 0.5}, sys)
    p = sys.index.to_dict(res.p_star)
    assert sum(p.values()) == pytest.approx(1.0, abs=1e-3)
    for v in p.values():
        assert v == pytest.approx(1 / 3, abs=1e-2)


def test_projection_complement():
    sys = system_from_relations([Relation(RelationType.COMPLEMENT, ("y", "n"))])
    res = project({"y": 0.7, "n": 0.7}, sys)
    p = sys.index.to_dict(res.p_star)
    assert p["y"] + p["n"] == pytest.approx(1.0, abs=1e-3)
    assert p["y"] == pytest.approx(0.5, abs=1e-2)


def test_projection_composition():
    sys = system_from_relations([Relation(RelationType.COMPOSITION, ("p", "c1", "c2"))])
    res = project({"p": 0.8, "c1": 0.3, "c2": 0.3}, sys)
    p = sys.index.to_dict(res.p_star)
    assert p["p"] == pytest.approx(p["c1"] + p["c2"], abs=1e-3)


def test_projection_reduces_violation_after():
    sys = system_from_relations([
        Relation(RelationType.MUTUAL_EXCLUSION, ("a", "b")),
        Relation(RelationType.EXHAUSTIVE, ("a", "b", "c")),
    ])
    q = sys.index.vector({"a": 0.7, "b": 0.6, "c": 0.2})
    before = evaluate_violations(sys, q)
    res = project({"a": 0.7, "b": 0.6, "c": 0.2}, sys)
    after = evaluate_violations(sys, res.p_star)
    assert before.total_magnitude > 0.1
    assert after.total_magnitude < TOL


def test_projection_l1_objective_uses_highs():
    sys = system_from_relations([Relation(RelationType.MUTUAL_EXCLUSION, ("a", "b"))])
    res = project({"a": 0.7, "b": 0.6}, sys, objective="l1")
    p = sys.index.to_dict(res.p_star)
    assert p["a"] + p["b"] <= 1.0 + 1e-3
    assert res.solver in ("HIGHS", "SCS")  # HiGHS preferred; SCS fallback


def test_soft_mode_high_rho_approaches_feasible():
    sys = system_from_relations([Relation(RelationType.MUTUAL_EXCLUSION, ("a", "b"))])
    q = {"a": 0.7, "b": 0.6}
    soft = project(q, sys, mode="soft", rho=1000.0)
    after = evaluate_violations(sys, soft.p_star)
    assert after.total_magnitude < 1e-2


def test_solve_time_recorded():
    sys = system_from_relations([Relation(RelationType.EXHAUSTIVE, ("a", "b"))])
    res = project({"a": 0.6, "b": 0.6}, sys)
    assert res.solve_time_s >= 0.0


def test_liquidity_reliability_weights_monotone():
    liq = {"a": 1e5, "b": 1e2}
    spr = {"a": 0.001, "b": 0.05}
    w = liquidity_reliability_weights(liq, spr, keys=["a", "b"])
    assert w["a"] > w["b"]   # more liquid + tighter spread -> higher trust
