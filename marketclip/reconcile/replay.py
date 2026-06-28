"""Historical replay + calibration on resolved Polymarket events.

A `ReplayMarket` is one resolved binary market: its YES-token price trajectory
plus the known binary outcome. Resolved negRisk events form a clean partition
(exactly one member resolves YES, so Σ outcomes == 1), which gives both:

  * a **time-series replay**: at each point in the event's life, how incoherent
    were the joint midpoints (Σ YES − 1), and how much does reconciliation reduce
    that incoherence;
  * a **calibration test**: are the raw midpoints well-calibrated against the
    realized outcomes, and does enforcing the partition constraint (Σ == 1)
    improve the Brier score / calibration?

No PnL is claimed — this is a forecast-quality study on midpoint data.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np

from .constraints import system_from_relations
from .feasibility import evaluate_violations
from .metrics import brier_score, calibration_bins
from .projection import project
from .relations.types import Provenance, Relation, RelationType


@dataclass(frozen=True)
class ReplayMarket:
    market_id: str
    yes_token: str
    event_id: str
    event_title: str
    outcome: int                         # resolved YES value, 0 or 1
    history: tuple[tuple[int, float], ...]  # (unix_t, price) ascending

    def price_at(self, t: int) -> float:
        """Interpolated YES price at time t (clamped to the observed span)."""
        if not self.history:
            return 0.5
        ts = np.array([h[0] for h in self.history], dtype=float)
        ps = np.array([h[1] for h in self.history], dtype=float)
        return float(np.interp(t, ts, ps))

    def price_at_fraction(self, frac: float) -> float:
        """YES price at `frac` of the way through the history (0=start, 1=end)."""
        if not self.history:
            return 0.5
        t0, t1 = self.history[0][0], self.history[-1][0]
        return self.price_at(int(t0 + frac * (t1 - t0)))

    def to_dict(self) -> dict:
        return {"market_id": self.market_id, "yes_token": self.yes_token,
                "event_id": self.event_id, "event_title": self.event_title,
                "outcome": self.outcome, "history": [list(h) for h in self.history]}

    @classmethod
    def from_dict(cls, d: dict) -> "ReplayMarket":
        return cls(
            market_id=str(d["market_id"]), yes_token=str(d["yes_token"]),
            event_id=str(d["event_id"]), event_title=d.get("event_title", ""),
            outcome=int(d["outcome"]),
            history=tuple((int(t), float(p)) for t, p in d.get("history", [])),
        )


def write_replay(markets: Iterable[ReplayMarket], path: str | os.PathLike) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for m in markets:
            f.write(json.dumps(m.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_replay(path: str | os.PathLike) -> Iterator[ReplayMarket]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield ReplayMarket.from_dict(json.loads(line))


def group_by_event(markets: Sequence[ReplayMarket]) -> dict[str, list[ReplayMarket]]:
    out: dict[str, list[ReplayMarket]] = {}
    for m in markets:
        out.setdefault(m.event_id, []).append(m)
    return out


def _event_relation(markets: Sequence[ReplayMarket]) -> Relation:
    nodes = tuple(m.yes_token for m in markets)
    return Relation(RelationType.EXHAUSTIVE, nodes, Provenance.STRUCTURAL, 1.0,
                    f"event:{markets[0].event_id}")


def replay_event_timeseries(markets: Sequence[ReplayMarket], grid: int = 30) -> dict:
    """Partition incoherence over the event's life, before vs after reconciliation."""
    if len(markets) < 2:
        return {"n_steps": 0}
    t0 = max(m.history[0][0] for m in markets if m.history)
    t1 = min(m.history[-1][0] for m in markets if m.history)
    if t1 <= t0:
        return {"n_steps": 0}
    rel = _event_relation(markets)
    system = system_from_relations([rel])
    times = np.linspace(t0, t1, grid)
    before, after, dist = [], [], []
    for t in times:
        obs = {m.yes_token: m.price_at(int(t)) for m in markets}
        v = system.index.vector(obs)
        before.append(evaluate_violations(system, v).total_magnitude)
        res = project(obs, system)
        after.append(evaluate_violations(system, res.p_star).total_magnitude)
        dist.append(res.distortion_l2)
    return {
        "n_steps": grid, "event_id": markets[0].event_id,
        "viol_before_mean": float(np.mean(before)),
        "viol_after_mean": float(np.mean(after)),
        "viol_before_final": float(before[-1]),
        "distortion_mean": float(np.mean(dist)),
    }


def calibration_compare(
    markets: Sequence[ReplayMarket],
    fraction: float = 0.5,
    n_bins: int = 10,
) -> dict:
    """Brier + calibration for raw vs partition-reconciled midpoints.

    Predictions are each market's YES midpoint at `fraction` of its life; outcomes
    are the realized YES resolutions. Reconciliation projects each event's
    midpoints onto Σ == 1 before scoring.
    """
    raw_preds, outcomes, rec_preds = [], [], []
    for ev_id, ms in group_by_event(markets).items():
        if len(ms) < 2:
            continue
        obs = {m.yes_token: float(np.clip(m.price_at_fraction(fraction), 1e-6, 1 - 1e-6)) for m in ms}
        system = system_from_relations([_event_relation(ms)])
        rec = system.index.to_dict(project(obs, system).p_star)
        for m in ms:
            raw_preds.append(obs[m.yes_token])
            rec_preds.append(float(np.clip(rec[m.yes_token], 0.0, 1.0)))
            outcomes.append(int(m.outcome))

    return {
        "fraction": fraction, "n_predictions": len(outcomes),
        "n_events": sum(1 for ms in group_by_event(markets).values() if len(ms) >= 2),
        "raw": {"brier": brier_score(raw_preds, outcomes),
                "calibration": calibration_bins(raw_preds, outcomes, n_bins)},
        "reconciled": {"brier": brier_score(rec_preds, outcomes),
                       "calibration": calibration_bins(rec_preds, outcomes, n_bins)},
    }
