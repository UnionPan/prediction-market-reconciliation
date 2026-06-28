"""Quote-centric schema for reconciliation.

The training pipeline's `marketclip.data.MarketRecord` is *single-token* (one
outcome's trajectory aligned with text). Reconciliation instead needs a *market*
with all its outcome tokens and their current quotes, plus the event grouping
that yields structural relations. These complementary dataclasses live here and
do not modify the preserved training schema.

Node convention: one decision variable per outcome **token**, keyed by `token_id`.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Optional


@dataclass(frozen=True)
class Quote:
    """A point-in-time quote for one outcome token (prices are probabilities)."""
    token_id: str
    mid: float
    bid: Optional[float] = None
    ask: Optional[float] = None
    spread: Optional[float] = None
    book_bid_depth: float = 0.0     # summed size (USD-ish) on the bid near top
    book_ask_depth: float = 0.0     # summed size on the ask near top
    last_trade: Optional[float] = None

    @property
    def reliability(self) -> float:
        """Heuristic in [0,1]: tight spread + present quotes => more reliable.

        Used as a multiplicative factor in node trust weights.
        """
        s = self.spread if self.spread is not None else 0.05
        return float(1.0 / (1.0 + 20.0 * max(s, 0.0)))


@dataclass(frozen=True)
class OutcomeToken:
    token_id: str
    outcome: str            # "Yes"/"No" or a candidate label
    quote: Quote


@dataclass(frozen=True)
class MarketView:
    market_id: str
    condition_id: str = ""
    question: str = ""
    description: str = ""
    category: str = ""
    tags: tuple[str, ...] = ()
    event_id: Optional[str] = None
    event_title: str = ""
    neg_risk: bool = False
    tokens: tuple[OutcomeToken, ...] = ()
    volume: float = 0.0
    liquidity: float = 0.0
    closed: Optional[bool] = None
    end_ts: Optional[int] = None        # unix seconds

    # ---- accessors ----
    def token(self, outcome: str) -> Optional[OutcomeToken]:
        for t in self.tokens:
            if t.outcome.lower() == outcome.lower():
                return t
        return None

    @property
    def yes_token(self) -> Optional[OutcomeToken]:
        return self.token("Yes") or (self.tokens[0] if self.tokens else None)

    @property
    def yes_node(self) -> Optional[str]:
        t = self.yes_token
        return t.token_id if t else None

    @property
    def yes_mid(self) -> Optional[float]:
        t = self.yes_token
        return t.quote.mid if t else None

    # ---- serialization ----
    def to_dict(self) -> dict:
        d = asdict(self)
        d["tags"] = list(self.tags)
        d["tokens"] = [
            {"token_id": t.token_id, "outcome": t.outcome, "quote": asdict(t.quote)}
            for t in self.tokens
        ]
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> "MarketView":
        toks = tuple(
            OutcomeToken(
                token_id=t["token_id"],
                outcome=t["outcome"],
                quote=Quote(**t["quote"]),
            )
            for t in d.get("tokens", [])
        )
        return cls(
            market_id=str(d["market_id"]),
            condition_id=d.get("condition_id", ""),
            question=d.get("question", ""),
            description=d.get("description", ""),
            category=d.get("category", ""),
            tags=tuple(d.get("tags", [])),
            event_id=d.get("event_id"),
            event_title=d.get("event_title", ""),
            neg_risk=bool(d.get("neg_risk", False)),
            tokens=toks,
            volume=float(d.get("volume", 0.0)),
            liquidity=float(d.get("liquidity", 0.0)),
            closed=d.get("closed"),
            end_ts=d.get("end_ts"),
        )

    @classmethod
    def from_json(cls, s: str) -> "MarketView":
        return cls.from_dict(json.loads(s))


@dataclass(frozen=True)
class EventGroup:
    """A Polymarket event grouping several markets (mutually-exclusive outcomes
    when `neg_risk` is True)."""
    event_id: str
    title: str = ""
    neg_risk: bool = False
    market_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "title": self.title,
            "neg_risk": self.neg_risk,
            "market_ids": list(self.market_ids),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "EventGroup":
        return cls(
            event_id=str(d["event_id"]),
            title=d.get("title", ""),
            neg_risk=bool(d.get("neg_risk", False)),
            market_ids=tuple(str(m) for m in d.get("market_ids", [])),
        )
