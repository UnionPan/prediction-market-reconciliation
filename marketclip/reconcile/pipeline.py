"""Reconciliation regimes: independent, local-neighborhood, and global projection.

- **independent**: leave every quote as-is (baseline).
- **local**: split the relation graph into connected components and project each
  component's quotes separately (many small QPs). This is the "reconcile only
  high-confidence local graph neighborhoods" regime.
- **global**: one projection over the whole gated relation set.

Relations below `min_confidence` are dropped before building constraints, so
low-confidence semantic edges never become hard constraints.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional, Sequence

import networkx as nx
import numpy as np

from .constraints import system_from_relations
from .projection import ProjectionResult, project
from .relations.types import Relation


def gate_relations(relations: Iterable[Relation], min_confidence: float) -> list[Relation]:
    return [r for r in relations if r.confidence >= min_confidence]


def relation_graph(relations: Iterable[Relation]) -> nx.Graph:
    """Undirected graph over node keys; members of a relation form a clique."""
    g = nx.Graph()
    for r in relations:
        ms = r.members
        g.add_nodes_from(ms)
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                g.add_edge(ms[i], ms[j])
    return g


def connected_relation_groups(
    relations: Sequence[Relation],
) -> list[tuple[set[str], list[Relation]]]:
    """Partition relations by connected component of the relation graph."""
    g = relation_graph(relations)
    comps = list(nx.connected_components(g))
    node_comp: dict[str, int] = {}
    for ci, comp in enumerate(comps):
        for n in comp:
            node_comp[n] = ci
    rels_by_comp: dict[int, list[Relation]] = defaultdict(list)
    for r in relations:
        rels_by_comp[node_comp[r.members[0]]].append(r)
    return [(comp, rels_by_comp[ci]) for ci, comp in enumerate(comps)]


@dataclass(frozen=True)
class ReconcileOutcome:
    regime: str
    p_star: dict[str, float]
    n_nodes_moved: int
    total_distortion_l2: float
    solve_times: list[float]            # per subproblem (for p50/p95 latency)
    total_solve_time: float
    n_components: int
    n_relations_used: int
    projections: tuple[ProjectionResult, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        return {
            "regime": self.regime,
            "n_nodes_moved": self.n_nodes_moved,
            "total_distortion_l2": self.total_distortion_l2,
            "total_solve_time": self.total_solve_time,
            "n_components": self.n_components,
            "n_relations_used": self.n_relations_used,
            "solve_times": self.solve_times,
        }


def reconcile(
    observed: Mapping[str, float],
    relations: Sequence[Relation],
    regime: str = "global",
    weights: Optional[Mapping[str, float]] = None,
    min_confidence: float = 0.0,
    objective: str = "l2",
    mode: str = "hard",
    rho: float = 100.0,
    move_tol: float = 1e-6,
) -> ReconcileOutcome:
    """Run one reconciliation regime over observed quotes."""
    observed = dict(observed)
    if regime == "independent":
        return ReconcileOutcome(
            regime="independent", p_star=dict(observed), n_nodes_moved=0,
            total_distortion_l2=0.0, solve_times=[], total_solve_time=0.0,
            n_components=0, n_relations_used=0,
        )

    gated = gate_relations(relations, min_confidence)

    if regime == "global":
        all_nodes = set().union(*[set(r.members) for r in gated]) if gated else set()
        groups: list[tuple[set[str], list[Relation]]] = [(all_nodes, gated)]
    elif regime == "local":
        groups = connected_relation_groups(gated) if gated else []
    else:
        raise ValueError("regime must be 'independent', 'local', or 'global'")

    p_star = dict(observed)
    solve_times: list[float] = []
    projections: list[ProjectionResult] = []

    for _nodes, rels in groups:
        if not rels:
            continue
        system = system_from_relations(rels)
        sub_q = {k: observed[k] for k in system.index.keys if k in observed}
        sub_w = None
        if weights is not None:
            sub_w = {k: weights.get(k, 1.0) for k in system.index.keys}
        res = project(sub_q, system, weights=sub_w, objective=objective, mode=mode, rho=rho)
        projections.append(res)
        solve_times.append(res.solve_time_s)
        p_star.update(system.index.to_dict(res.p_star))

    moved = sum(1 for k in observed if abs(p_star[k] - observed[k]) > move_tol)
    dist = float(np.sqrt(sum((p_star[k] - observed[k]) ** 2 for k in observed)))
    return ReconcileOutcome(
        regime=regime,
        p_star=p_star,
        n_nodes_moved=moved,
        total_distortion_l2=dist,
        solve_times=solve_times,
        total_solve_time=float(sum(solve_times)),
        n_components=len([g for g in groups if g[1]]),
        n_relations_used=len(gated),
        projections=tuple(projections),
    )
