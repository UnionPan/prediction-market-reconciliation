"""Persist MarketView quote snapshots + event groups to jsonl, read back offline.

Parallels the preserved training cache (`marketclip.data.fetch`) but stores the
quote-centric MarketView (all tokens + current quotes) rather than the
single-token training record. Fetch once, reconcile/replay many times offline.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Iterator, Optional

from .polymarket_quotes import QuoteClient, event_groups_from_views
from .schema import EventGroup, MarketView

DEFAULT_VIEWS = "quotes.jsonl"
DEFAULT_EVENTS = "events.jsonl"


def write_views(views: Iterable[MarketView], path: str | os.PathLike) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for v in views:
            f.write(v.to_json() + "\n")
            n += 1
    return n


def read_views(path: str | os.PathLike) -> Iterator[MarketView]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield MarketView.from_json(line)


def write_events(events: dict[str, EventGroup], path: str | os.PathLike) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ev in events.values():
            f.write(json.dumps(ev.to_dict(), ensure_ascii=False) + "\n")
    return len(events)


def read_events(path: str | os.PathLike) -> dict[str, EventGroup]:
    out: dict[str, EventGroup] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                ev = EventGroup.from_dict(json.loads(line))
                out[ev.event_id] = ev
    return out


def fetch_quote_cache(
    out_dir: str | os.PathLike = "data/cache",
    limit: int = 1000,
    closed: Optional[bool] = None,
    min_volume: float = 0.0,
    fetch_book: bool = False,
    refresh: bool = False,
    by_events: bool = True,
    min_event_markets: int = 2,
) -> tuple[int, str, str]:
    """Fetch MarketViews + event groups and persist to `out_dir`.

    `by_events=True` ingests markets grouped by Gamma event (so cross-market
    structural relations are populated); `False` uses the flat top-N market feed.
    Returns (n_views, views_path, events_path). Skips the network if the cache
    already exists and `refresh` is False.
    """
    out_dir = Path(out_dir)
    views_path = out_dir / DEFAULT_VIEWS
    events_path = out_dir / DEFAULT_EVENTS
    if views_path.exists() and not refresh:
        existing = sum(1 for _ in read_views(views_path))
        print(f"[quotes] cache hit: {views_path} ({existing} views). Use refresh=True to re-fetch.")
        return existing, str(views_path), str(events_path)

    client = QuoteClient()
    if by_events:
        views = list(client.collect_views_by_events(
            max_markets=limit, closed=closed, fetch_book=fetch_book,
            min_event_markets=min_event_markets,
        ))
    else:
        views = list(client.collect_views(
            limit=limit, closed=closed, min_volume=min_volume, fetch_book=fetch_book,
        ))
    n = write_views(views, views_path)
    events = event_groups_from_views(views)
    write_events(events, events_path)
    print(f"[quotes] wrote {n} views -> {views_path}; {len(events)} events -> {events_path}")
    return n, str(views_path), str(events_path)
