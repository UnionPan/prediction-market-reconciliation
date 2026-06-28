"""Kalshi source adapter — out-of-domain evaluation for reconciliation.

Kalshi is a second prediction-market venue with the same logical structure as
Polymarket: binary YES/NO markets grouped into events, and an event-level
`mutually_exclusive` flag that is the exact analog of Polymarket's `negRisk`.
Because the reconciliation layer consumes the source-agnostic `MarketView` /
`EventGroup` schema, the *entire* pipeline (structural relations → constraints →
projection → metrics) runs unchanged on Kalshi data.

Public read endpoints, no auth. Prices are integer cents (0–100) → probabilities.
"""
from __future__ import annotations

import time
from typing import Any, Iterator, Optional

import requests

from .schema import EventGroup, MarketView, OutcomeToken, Quote

KALSHI = "https://api.elections.kalshi.com/trade-api/v2"


def _cents(v: Any) -> Optional[float]:
    try:
        return float(v) / 100.0
    except (TypeError, ValueError):
        return None


class KalshiClient:
    def __init__(self, session: Optional[requests.Session] = None,
                 request_delay: float = 0.3, max_retries: int = 4, timeout: float = 20.0):
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": "MarketCLIP-reconcile/0.1 (research)",
                                     "Accept": "application/json"})
        self.request_delay = request_delay
        self.max_retries = max_retries
        self.timeout = timeout

    def _get(self, path: str, params: Optional[dict] = None) -> Any:
        delay = self.request_delay
        for attempt in range(self.max_retries):
            resp = self.session.get(f"{KALSHI}{path}", params=params, timeout=self.timeout)
            if resp.status_code == 429:
                time.sleep(delay * (2 ** attempt))
                continue
            resp.raise_for_status()
            time.sleep(self.request_delay)
            return resp.json()
        resp.raise_for_status()
        return None

    def iter_markets(self, limit: int = 1000, status: str = "open",
                     page_size: int = 200) -> Iterator[dict]:
        fetched, cursor = 0, None
        while fetched < limit:
            params = {"limit": min(page_size, limit - fetched), "status": status}
            if cursor:
                params["cursor"] = cursor
            page = self._get("/markets", params=params) or {}
            mks = page.get("markets", [])
            for m in mks:
                yield m
            fetched += len(mks)
            cursor = page.get("cursor")
            if not cursor or not mks:
                break

    def event_me_map(self, limit: int = 1000, status: str = "open") -> dict[str, dict]:
        """Map event_ticker -> {title, mutually_exclusive}."""
        out: dict[str, dict] = {}
        cursor = None
        fetched = 0
        while fetched < limit:
            params = {"limit": min(200, limit - fetched), "status": status}
            if cursor:
                params["cursor"] = cursor
            page = self._get("/events", params=params) or {}
            evs = page.get("events", [])
            for e in evs:
                out[e["event_ticker"]] = {"title": e.get("title", ""),
                                          "me": bool(e.get("mutually_exclusive"))}
            fetched += len(evs)
            cursor = page.get("cursor")
            if not cursor or not evs:
                break
        return out

    def build_market_view(self, m: dict, me_map: dict[str, dict]) -> Optional[MarketView]:
        ticker = m.get("ticker")
        if not ticker:
            return None
        yes_bid, yes_ask = _cents(m.get("yes_bid")), _cents(m.get("yes_ask"))
        last = _cents(m.get("last_price"))
        if yes_bid is not None and yes_ask is not None:
            yes_mid: Optional[float] = 0.5 * (yes_bid + yes_ask)
            spread = yes_ask - yes_bid
        elif last is not None:
            yes_mid, spread = last, None
        else:
            yes_mid, spread = None, None
        if yes_mid is None:
            return None

        ev_ticker = m.get("event_ticker", "")
        ev = me_map.get(ev_ticker, {})
        yes_tok, no_tok = f"{ticker}:YES", f"{ticker}:NO"
        tokens = (
            OutcomeToken(yes_tok, "Yes", Quote(yes_tok, mid=yes_mid, bid=yes_bid,
                                              ask=yes_ask, spread=spread)),
            OutcomeToken(no_tok, "No", Quote(no_tok, mid=1.0 - yes_mid,
                                            bid=(1 - yes_ask) if yes_ask is not None else None,
                                            ask=(1 - yes_bid) if yes_bid is not None else None,
                                            spread=spread)),
        )
        return MarketView(
            market_id=ticker, condition_id=ticker, question=m.get("title", ""),
            category=m.get("category", ""), tags=(),
            event_id=ev_ticker or None, event_title=ev.get("title", ""),
            neg_risk=ev.get("me", False), tokens=tokens,
            volume=float(m.get("volume", 0) or 0), liquidity=float(m.get("liquidity", 0) or 0),
            closed=(m.get("status") != "open"),
        )

    def collect_views(self, limit: int = 1000, status: str = "open") -> list[MarketView]:
        me_map = self.event_me_map(status=status)
        views = []
        for m in self.iter_markets(limit=limit, status=status):
            mv = self.build_market_view(m, me_map)
            if mv is not None:
                views.append(mv)
        return views


def kalshi_event_groups(views) -> dict[str, EventGroup]:
    groups: dict[str, dict] = {}
    for v in views:
        if not v.event_id:
            continue
        g = groups.setdefault(v.event_id, {"title": v.event_title, "me": False, "ids": []})
        g["me"] = g["me"] or v.neg_risk
        g["ids"].append(v.market_id)
    return {k: EventGroup(k, g["title"], g["me"], tuple(g["ids"])) for k, g in groups.items()}
