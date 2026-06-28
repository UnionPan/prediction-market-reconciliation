"""Canonical, source-agnostic schema for a prediction-market record.

A MarketRecord bundles the two information streams MarketCLIP aligns:

  * semantic stream  -> question, description, category, tags  (natural language)
  * market  stream  -> price/volume/liquidity trajectory + scalar stats

Source adapters (e.g. polymarket.py) are responsible for populating this schema
so the rest of the pipeline never depends on a specific exchange's JSON shape.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional
import json


@dataclass
class PricePoint:
    """A single point on an outcome token's price trajectory."""
    t: int          # unix seconds
    p: float        # price in [0, 1] (implied probability of the outcome)


@dataclass
class MarketRecord:
    # --- identity ---
    market_id: str
    source: str = "polymarket"
    token_id: Optional[str] = None      # the specific outcome token the series belongs to
    outcome: Optional[str] = None       # e.g. "Yes"

    # --- semantic stream ---
    question: str = ""
    description: str = ""
    category: str = ""
    tags: list[str] = field(default_factory=list)

    # --- market stream: trajectory ---
    history: list[PricePoint] = field(default_factory=list)

    # --- market stream: scalar stats (raw, un-normalized) ---
    volume: float = 0.0
    liquidity: float = 0.0
    last_price: Optional[float] = None

    # --- lifecycle ---
    start_ts: Optional[int] = None
    end_ts: Optional[int] = None
    closed: Optional[bool] = None

    # ---- serialization helpers ----
    def to_json(self) -> str:
        d = asdict(self)
        d["history"] = [[pp["t"], pp["p"]] for pp in d["history"]]
        return json.dumps(d, ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> "MarketRecord":
        d = json.loads(s)
        d["history"] = [PricePoint(t=int(t), p=float(p)) for t, p in d.get("history", [])]
        d["tags"] = list(d.get("tags", []))
        return cls(**d)

    def is_valid(self, min_points: int = 4) -> bool:
        """A record is usable for contrastive training if it has text and a series."""
        has_text = bool(self.question.strip())
        has_series = len(self.history) >= min_points
        return has_text and has_series
