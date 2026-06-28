"""Live Polymarket -> MarketView adapter for reconciliation.

Reuses the preserved training adapter `PolymarketClient` (its rate-limited `_get`
and `iter_markets`) and adds quote/event extraction:

  * both outcome tokens per market (YES + NO) with mid/bid/ask/spread,
  * event id / title / negRisk grouping (for structural relations),
  * optional live order-book snapshots (`/book`) with top-of-book depth.

No auth; read endpoints only. See notes/ARCHITECTURE.md and the verified API
surface in memory `reconcile-polymarket-api-2026`.
"""
from __future__ import annotations

from typing import Iterable, Iterator, Optional

import requests

from ..data.sources.polymarket import (
    CLOB,
    GAMMA,
    PolymarketClient,
    _parse_listish,
    _to_float,
    _to_unix,
)
from .schema import EventGroup, MarketView, OutcomeToken, Quote


class QuoteClient(PolymarketClient):
    """Extends PolymarketClient with MarketView / order-book extraction."""

    def book_quote(self, token_id: str, depth_band: float = 0.05) -> Quote:
        """Snapshot one token's order book into a Quote (best bid/ask + top depth)."""
        data = self._get(f"{CLOB}/book", params={"token_id": token_id}) or {}
        bids = data.get("bids", []) or []
        asks = data.get("asks", []) or []

        def _px(side):
            out = []
            for lvl in side:
                try:
                    out.append((float(lvl["price"]), float(lvl["size"])))
                except (KeyError, TypeError, ValueError):
                    continue
            return out

        bb = _px(bids)
        aa = _px(asks)
        best_bid = max((p for p, _ in bb), default=None)
        best_ask = min((p for p, _ in aa), default=None)
        if best_bid is not None and best_ask is not None:
            mid = 0.5 * (best_bid + best_ask)
            spread = best_ask - best_bid
        else:
            mid = best_bid if best_bid is not None else (best_ask if best_ask is not None else 0.5)
            spread = None
        bid_depth = sum(s for p, s in bb if best_bid is not None and p >= best_bid - depth_band)
        ask_depth = sum(s for p, s in aa if best_ask is not None and p <= best_ask + depth_band)
        last = data.get("last_trade_price")
        return Quote(
            token_id=token_id, mid=float(mid), bid=best_bid, ask=best_ask,
            spread=spread, book_bid_depth=float(bid_depth), book_ask_depth=float(ask_depth),
            last_trade=_to_float(last, None) if last is not None else None,
        )

    def build_market_view(self, market: dict, fetch_book: bool = False) -> Optional[MarketView]:
        token_ids = _parse_listish(market.get("clobTokenIds"))
        outcomes = _parse_listish(market.get("outcomes"))
        prices = _parse_listish(market.get("outcomePrices"))
        if not token_ids:
            return None

        events = market.get("events") or []
        event_id = str(events[0].get("id")) if events else None
        event_title = events[0].get("title", "") if events else ""
        neg_risk = bool(market.get("negRisk")
                        or (events[0].get("negRisk", False) if events else False))

        market_spread = _to_float(market.get("spread"), None)
        best_bid = _to_float(market.get("bestBid"), None) if market.get("bestBid") is not None else None
        best_ask = _to_float(market.get("bestAsk"), None) if market.get("bestAsk") is not None else None
        last = _to_float(market.get("lastTradePrice"), None) if market.get("lastTradePrice") is not None else None

        # YES (index-0) mid via a robust fallback chain so resolved/illiquid
        # markets with empty outcomePrices are NOT defaulted to 0.5 (which would
        # corrupt event-partition sums). Order: outcomePrices -> bid/ask mid ->
        # lastTradePrice.
        def _price_at(idx: int):
            if idx < len(prices) and prices[idx] not in ("", None):
                return _to_float(prices[idx], None)
            return None

        yes_mid = _price_at(0)
        # Only trust the book if it is a *real* book — Gamma returns a degenerate
        # (bestBid=0, bestAsk=1) placeholder for resolved/empty markets, whose
        # midpoint 0.5 would be badly wrong. lastTradePrice carries the truth there.
        book_ok = (best_bid is not None and best_ask is not None
                   and (best_ask - best_bid) <= 0.5)
        if yes_mid is None and book_ok:
            yes_mid = 0.5 * (best_bid + best_ask)
        if yes_mid is None and last is not None:
            yes_mid = last

        toks: list[OutcomeToken] = []
        for i, tid in enumerate(token_ids):
            tid = str(tid)
            outcome = str(outcomes[i]) if i < len(outcomes) else f"outcome{i}"
            if i == 0:
                mid = yes_mid
            else:
                mid = _price_at(i)
                if mid is None and yes_mid is not None:
                    mid = 1.0 - yes_mid

            if fetch_book:
                try:
                    q = self.book_quote(tid)
                    if mid is not None and q.mid in (0.5, None):
                        q = Quote(tid, mid=mid, bid=q.bid, ask=q.ask, spread=q.spread,
                                  book_bid_depth=q.book_bid_depth, book_ask_depth=q.book_ask_depth,
                                  last_trade=q.last_trade)
                except requests.HTTPError:
                    q = Quote(tid, mid=mid if mid is not None else 0.5, spread=market_spread)
            else:
                if i == 0:
                    bid, ask, spr = best_bid, best_ask, market_spread
                else:
                    bid = (1.0 - best_ask) if best_ask is not None else None
                    ask = (1.0 - best_bid) if best_bid is not None else None
                    spr = market_spread
                q = Quote(tid, mid=mid if mid is not None else 0.5, bid=bid, ask=ask,
                          spread=spr, last_trade=last if i == 0 else None)
            toks.append(OutcomeToken(tid, outcome, q))

        tags = [t.get("label", t) if isinstance(t, dict) else t
                for t in _parse_listish(market.get("tags"))]
        return MarketView(
            market_id=str(market.get("id")),
            condition_id=str(market.get("conditionId", "")),
            question=market.get("question") or "",
            description=market.get("description") or "",
            category=market.get("category") or "",
            tags=tuple(str(t) for t in tags),
            event_id=event_id,
            event_title=event_title,
            neg_risk=neg_risk,
            tokens=tuple(toks),
            volume=_to_float(market.get("volumeNum", market.get("volume"))),
            liquidity=_to_float(market.get("liquidityNum", market.get("liquidity"))),
            closed=market.get("closed"),
            end_ts=_to_unix(market.get("endDate")),
        )

    def collect_views(
        self,
        limit: int = 1000,
        closed: Optional[bool] = None,
        order: str = "volume",
        ascending: bool = False,
        min_volume: float = 0.0,
        fetch_book: bool = False,
        require_tokens: int = 2,
        progress: bool = True,
    ) -> Iterator[MarketView]:
        """Iterate Gamma markets and yield MarketViews (with >= require_tokens tokens)."""
        it: Iterable[dict] = self.iter_markets(limit=limit, closed=closed, order=order, ascending=ascending)
        if progress:
            try:
                from tqdm import tqdm
                it = tqdm(it, total=limit, desc="quotes")
            except ImportError:
                pass
        for market in it:
            if _to_float(market.get("volumeNum", market.get("volume"))) < min_volume:
                continue
            try:
                mv = self.build_market_view(market, fetch_book=fetch_book)
            except requests.HTTPError:
                continue
            if mv is not None and len(mv.tokens) >= require_tokens:
                yield mv

    # ---------------- event-grouped ingestion ----------------
    def iter_events(
        self,
        limit: int = 1000,
        closed: Optional[bool] = None,
        order: str = "volume24hr",
        ascending: bool = False,
        page_size: int = 50,
    ) -> Iterator[dict]:
        """Yield raw Gamma event dicts (each with nested `markets`), paginated."""
        fetched = 0
        offset = 0
        while fetched < limit:
            batch = min(page_size, limit - fetched)
            params = {"limit": batch, "offset": offset, "order": order,
                      "ascending": str(ascending).lower()}
            if closed is not None:
                params["closed"] = str(closed).lower()
            page = self._get(f"{GAMMA}/events", params=params)
            if not page:
                break
            for e in page:
                yield e
            n = len(page)
            fetched += n
            offset += n
            if n < batch:
                break

    def collect_views_by_events(
        self,
        max_markets: int = 1000,
        max_events: int = 100000,
        closed: Optional[bool] = None,
        order: str = "volume24hr",
        min_event_markets: int = 2,
        fetch_book: bool = False,
        progress: bool = True,
    ) -> Iterator[MarketView]:
        """Ingest markets grouped by event so cross-market (mutual-exclusion /
        exhaustive) structural relations are populated. Only events with at least
        `min_event_markets` member markets are kept."""
        it: Iterable[dict] = self.iter_events(limit=max_events, closed=closed, order=order)
        if progress:
            try:
                from tqdm import tqdm
                it = tqdm(it, desc="events")
            except ImportError:
                pass
        count = 0
        for e in it:
            mks = e.get("markets") or []
            if len(mks) < min_event_markets:
                continue
            ctx = [{"id": str(e.get("id")), "title": e.get("title", ""),
                    "negRisk": bool(e.get("negRisk"))}]
            for m in mks:
                m = dict(m)
                m.setdefault("events", ctx)
                try:
                    mv = self.build_market_view(m, fetch_book=fetch_book)
                except requests.HTTPError:
                    continue
                if mv is not None and len(mv.tokens) >= 2:
                    yield mv
                    count += 1
            if count >= max_markets:
                break


def event_groups_from_views(views: Iterable[MarketView]) -> dict[str, EventGroup]:
    """Reconstruct EventGroups from collected MarketViews (coverage = present markets)."""
    groups: dict[str, dict] = {}
    for v in views:
        if not v.event_id:
            continue
        g = groups.setdefault(v.event_id, {"title": v.event_title, "neg_risk": False, "ids": []})
        g["neg_risk"] = g["neg_risk"] or v.neg_risk
        g["ids"].append(v.market_id)
    return {
        eid: EventGroup(eid, g["title"], g["neg_risk"], tuple(g["ids"]))
        for eid, g in groups.items()
    }
