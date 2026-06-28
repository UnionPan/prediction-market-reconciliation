"""Inventory-aware spread adjustment around reconciled fair values.

Given a repaired (coherent) midpoint as fair value, produce target bid/ask quotes
that (a) skew with inventory to mean-revert the book toward flat and (b) widen
when reconciliation is uncertain (large repair shift or low relation confidence).

This is an Avellaneda–Stoikov-style reservation-price skew, but it ONLY computes
target quotes — it never submits orders and claims no PnL.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


@dataclass(frozen=True)
class QuoteAdjustment:
    token_id: str
    fair: float          # reconciled mid used as fair value
    reservation: float   # inventory-skewed reservation price
    bid: float
    ask: float
    half_spread: float
    skew: float

    @property
    def spread(self) -> float:
        return self.ask - self.bid


def adjust_quote(
    token_id: str,
    fair: float,
    base_half_spread: float = 0.01,
    inventory: float = 0.0,
    inventory_limit: float = 100.0,
    risk_aversion: float = 1.0,
    coherence_penalty: float = 0.0,
) -> QuoteAdjustment:
    """Skew + widen a quote around the reconciled fair value.

    - `inventory` > 0 (long) skews the reservation price **down** so the ask is
      more attractive (sheds inventory); < 0 (short) skews up.
    - `coherence_penalty` (>= 0) widens the half-spread, e.g. proportional to the
      reconciliation shift |p* - q| or to (1 - relation_confidence).
    """
    norm_inv = max(-1.0, min(1.0, inventory / inventory_limit if inventory_limit else 0.0))
    skew = -risk_aversion * norm_inv * base_half_spread
    reservation = _clip01(fair + skew)
    half = base_half_spread * (1.0 + max(0.0, coherence_penalty))
    bid = _clip01(reservation - half)
    ask = _clip01(reservation + half)
    return QuoteAdjustment(token_id, fair, reservation, bid, ask, half, skew)


def adjust_book(
    repaired: Mapping[str, float],
    observed: Optional[Mapping[str, float]] = None,
    inventory: Optional[Mapping[str, float]] = None,
    base_half_spread: float = 0.01,
    inventory_limit: float = 100.0,
    risk_aversion: float = 1.0,
    coherence_scale: float = 1.0,
) -> dict[str, QuoteAdjustment]:
    """Apply inventory-aware adjustment across a set of reconciled quotes.

    The coherence penalty for each token is `coherence_scale * |repaired - observed|`
    (bigger repairs => wider spread), when `observed` is provided.
    """
    inventory = inventory or {}
    observed = observed or {}
    out: dict[str, QuoteAdjustment] = {}
    for tid, fair in repaired.items():
        pen = 0.0
        if tid in observed:
            pen = coherence_scale * abs(fair - observed[tid])
        out[tid] = adjust_quote(
            tid, fair, base_half_spread=base_half_spread,
            inventory=inventory.get(tid, 0.0), inventory_limit=inventory_limit,
            risk_aversion=risk_aversion, coherence_penalty=pen,
        )
    return out
