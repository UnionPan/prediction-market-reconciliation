"""Synthetic markets with planted dependency graphs and injected mispricing.

`make_scenario` builds a set of ground-truth relations together with a *coherent*
true price vector that satisfies them by construction, then injects mispricing
noise to produce the observed (incoherent) quotes. Reconciliation should both
reduce constraint violations and move the observed quotes back toward the truth.

Everything is seeded and deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .relations.types import Provenance, Relation, RelationType


@dataclass(frozen=True)
class SyntheticScenario:
    relations: list[Relation]            # ground-truth planted relations
    true_prices: dict[str, float]        # coherent (feasible) prices
    observed: dict[str, float]           # observed = clip(true + noise)
    liquidity: dict[str, float]
    spread: dict[str, float]
    meta: dict = field(default_factory=dict)

    @property
    def nodes(self) -> list[str]:
        return list(self.true_prices.keys())


def make_scenario(
    seed: int = 0,
    n_exhaustive_groups: int = 3,
    group_size_range: tuple[int, int] = (3, 5),
    n_implications: int = 4,
    n_compositions: int = 2,
    n_complement_pairs: int = 3,
    mispricing_sigma: float = 0.05,
    liquidity_range: tuple[float, float] = (1e3, 1e6),
    spread_range: tuple[float, float] = (0.001, 0.05),
) -> SyntheticScenario:
    """Generate a planted-graph scenario.

    Families planted:
      * exhaustive groups  (Σ YES == 1; a partition / negRisk event)
      * complement pairs    (YES + NO == 1)
      * implications        (a ⟹ b, true prices satisfy p_a <= p_b)
      * compositions        (parent == Σ children, true prices satisfy it)
    """
    rng = np.random.default_rng(seed)
    relations: list[Relation] = []
    true: dict[str, float] = {}
    nid = 0

    def new_node(p: float) -> str:
        nonlocal nid
        k = f"n{nid}"
        nid += 1
        true[k] = float(p)
        return k

    # 1) exhaustive groups (partition): Dirichlet sums to 1
    for g in range(n_exhaustive_groups):
        k = int(rng.integers(group_size_range[0], group_size_range[1] + 1))
        probs = rng.dirichlet(np.ones(k))
        probs = np.clip(probs, 1e-3, None)
        probs = probs / probs.sum()        # keep an exact partition after flooring
        members = [new_node(float(p)) for p in probs]
        relations.append(Relation(RelationType.EXHAUSTIVE, tuple(members),
                                  Provenance.SYNTHETIC, 1.0, f"event{g}"))

    # 2) complement pairs: YES + NO == 1
    for c in range(n_complement_pairs):
        py = float(rng.uniform(0.1, 0.9))
        y = new_node(py)
        n = new_node(1.0 - py)
        relations.append(Relation(RelationType.COMPLEMENT, (y, n),
                                  Provenance.SYNTHETIC, 1.0, f"complement{c}"))

    # 3) implications: ensure true p_src <= p_dst
    pool = list(true.keys())
    for i in range(n_implications):
        a, b = rng.choice(pool, size=2, replace=False)
        if true[a] > true[b]:
            a, b = b, a   # orient so the truth satisfies p_a <= p_b
        relations.append(Relation(RelationType.IMPLICATION, (a, b),
                                  Provenance.SYNTHETIC, 1.0, f"impl{i}"))

    # 4) compositions: parent == Σ children (children fresh so it always holds)
    for j in range(n_compositions):
        kc = int(rng.integers(2, 4))
        child_probs = rng.uniform(0.05, 0.3, size=kc)
        children = [new_node(float(p)) for p in child_probs]
        s = sum(true[c] for c in children)   # <= 0.9 < 1, so no clipping needed
        parent = new_node(float(s))
        relations.append(Relation(RelationType.COMPOSITION, tuple([parent, *children]),
                                  Provenance.SYNTHETIC, 1.0, f"comp{j}"))

    # observed = true + gaussian mispricing, clipped to (0,1)
    observed = {
        k: float(np.clip(v + rng.normal(0.0, mispricing_sigma), 1e-3, 1 - 1e-3))
        for k, v in true.items()
    }
    liquidity = {k: float(rng.uniform(*liquidity_range)) for k in true}
    spread = {k: float(rng.uniform(*spread_range)) for k in true}

    return SyntheticScenario(
        relations=relations,
        true_prices=true,
        observed=observed,
        liquidity=liquidity,
        spread=spread,
        meta={
            "seed": seed,
            "n_nodes": len(true),
            "n_relations": len(relations),
            "mispricing_sigma": mispricing_sigma,
        },
    )


def add_false_relations(
    scenario: SyntheticScenario,
    n_false: int,
    rtype: RelationType = RelationType.MUTUAL_EXCLUSION,
    confidence: float = 0.6,
    seed: int = 123,
) -> list[Relation]:
    """Return scenario.relations plus `n_false` spurious relations between random
    nodes (NOT satisfied by the true prices). Used to study robustness to false
    relation edges (ablation)."""
    rng = np.random.default_rng(seed)
    nodes = scenario.nodes
    extra: list[Relation] = []
    for i in range(n_false):
        a, b = rng.choice(nodes, size=2, replace=False)
        if rtype is RelationType.IMPLICATION:
            # orient against the truth so it actually conflicts
            if scenario.true_prices[a] <= scenario.true_prices[b]:
                a, b = b, a
            members = (a, b)
        else:
            members = (a, b)
        extra.append(Relation(rtype, members, Provenance.SEMANTIC, confidence, f"false{i}"))
    return list(scenario.relations) + extra
