"""Polymarket source adapter.

Two public, no-auth APIs are used:

  * Gamma  (https://gamma-api.polymarket.com)   -> market/event metadata  [semantic stream]
  * CLOB   (https://clob.polymarket.com)        -> /prices-history         [market stream]

Gamma encodes several list-valued fields as JSON *strings*
(e.g. clobTokenIds = '["123...","456..."]'), so they are parsed defensively.

Notes
-----
* Read endpoints need no authentication.
* Gamma is rate-limited (~60 req/min). A polite delay + exponential backoff
  on HTTP 429 is built in.
* `prices-history` is keyed by the outcome *token id*, not the market id.
"""
from __future__ import annotations

import ast
import time
from typing import Any, Iterable, Iterator, Optional

import requests

from ..schema import MarketRecord, PricePoint

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"


def _parse_listish(value: Any) -> list:
    """Gamma returns lists either as real lists or JSON-encoded strings."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return []
        try:
            parsed = ast.literal_eval(s)
            return list(parsed) if isinstance(parsed, (list, tuple)) else [parsed]
        except (ValueError, SyntaxError):
            return [s]
    return [value]


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _to_unix(value: Any) -> Optional[int]:
    """Parse an ISO-8601 timestamp (Gamma's startDate/endDate) to unix seconds."""
    if not value:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    try:
        from datetime import datetime
        s = str(value).replace("Z", "+00:00")
        return int(datetime.fromisoformat(s).timestamp())
    except (ValueError, TypeError):
        return None


class PolymarketClient:
    def __init__(
        self,
        session: Optional[requests.Session] = None,
        request_delay: float = 0.4,
        max_retries: int = 4,
        timeout: float = 20.0,
    ):
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": "MarketCLIP/0.1 (research)"})
        self.request_delay = request_delay
        self.max_retries = max_retries
        self.timeout = timeout

    # ---------------- low-level GET with backoff ----------------
    def _get(self, url: str, params: Optional[dict] = None) -> Any:
        delay = self.request_delay
        for attempt in range(self.max_retries):
            resp = self.session.get(url, params=params, timeout=self.timeout)
            if resp.status_code == 429:
                wait = delay * (2 ** attempt)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            time.sleep(self.request_delay)
            return resp.json()
        resp.raise_for_status()  # exhausted retries
        return None

    # ---------------- Gamma: metadata ----------------
    def iter_markets(
        self,
        limit: int = 500,
        closed: Optional[bool] = None,
        order: str = "volume",
        ascending: bool = False,
        page_size: int = 100,
    ) -> Iterator[dict]:
        """Yield raw Gamma market dicts, paginating until `limit` is reached."""
        fetched = 0
        offset = 0
        while fetched < limit:
            batch = min(page_size, limit - fetched)
            params: dict[str, Any] = {
                "limit": batch,
                "offset": offset,
                "order": order,
                "ascending": str(ascending).lower(),
            }
            if closed is not None:
                params["closed"] = str(closed).lower()
            page = self._get(f"{GAMMA}/markets", params=params)
            if not page:
                break
            for m in page:
                yield m
            n = len(page)
            fetched += n
            offset += n
            if n < batch:
                break  # no more pages

    # ---------------- CLOB: price history ----------------
    def price_history(
        self,
        token_id: str,
        interval: str = "max",
        fidelity: int = 60,
    ) -> list[PricePoint]:
        """Historical price series for one outcome token.

        Returns implied-probability points {t: unix_s, p: price in [0,1]}.
        """
        params = {"market": token_id, "interval": interval, "fidelity": fidelity}
        data = self._get(f"{CLOB}/prices-history", params=params)
        hist = (data or {}).get("history", [])
        out: list[PricePoint] = []
        for pt in hist:
            t = pt.get("t")
            p = pt.get("p")
            if t is None or p is None:
                continue
            out.append(PricePoint(t=int(t), p=float(p)))
        return out

    # ---------------- compose into MarketRecords ----------------
    def build_record(
        self,
        market: dict,
        interval: str = "max",
        fidelity: int = 60,
        outcome_index: int = 0,
    ) -> Optional[MarketRecord]:
        """Turn a Gamma market dict into a MarketRecord with its price series.

        `outcome_index` selects which outcome token's trajectory to attach
        (0 = first outcome, typically "Yes").
        """
        token_ids = _parse_listish(market.get("clobTokenIds"))
        outcomes = _parse_listish(market.get("outcomes"))
        prices = _parse_listish(market.get("outcomePrices"))
        if not token_ids:
            return None
        idx = min(outcome_index, len(token_ids) - 1)
        token_id = str(token_ids[idx])

        history = self.price_history(token_id, interval=interval, fidelity=fidelity)

        tags = [t.get("label", t) if isinstance(t, dict) else t
                for t in _parse_listish(market.get("tags"))]

        last_price = None
        if idx < len(prices):
            last_price = _to_float(prices[idx], default=None) if prices[idx] != "" else None

        return MarketRecord(
            market_id=str(market.get("id")),
            source="polymarket",
            token_id=token_id,
            outcome=str(outcomes[idx]) if idx < len(outcomes) else None,
            question=market.get("question") or "",
            description=market.get("description") or "",
            category=market.get("category") or "",
            tags=[str(t) for t in tags],
            history=history,
            volume=_to_float(market.get("volumeNum", market.get("volume"))),
            liquidity=_to_float(market.get("liquidityNum", market.get("liquidity"))),
            last_price=last_price,
            start_ts=_to_unix(market.get("startDate")),
            end_ts=_to_unix(market.get("endDate")),
            closed=market.get("closed"),
        )

    def collect(
        self,
        limit: int = 500,
        closed: Optional[bool] = None,
        order: str = "volume",
        ascending: bool = False,
        min_volume: float = 0.0,
        interval: str = "max",
        fidelity: int = 60,
        min_points: int = 4,
        progress: bool = True,
    ) -> Iterator[MarketRecord]:
        """End-to-end: iterate markets, attach price series, yield valid records."""
        it: Iterable[dict] = self.iter_markets(
            limit=limit, closed=closed, order=order, ascending=ascending
        )
        if progress:
            try:
                from tqdm import tqdm
                it = tqdm(it, total=limit, desc="polymarket")
            except ImportError:
                pass
        for market in it:
            if _to_float(market.get("volumeNum", market.get("volume"))) < min_volume:
                continue
            try:
                rec = self.build_record(market, interval=interval, fidelity=fidelity)
            except requests.HTTPError:
                continue
            if rec is not None and rec.is_valid(min_points=min_points):
                yield rec
