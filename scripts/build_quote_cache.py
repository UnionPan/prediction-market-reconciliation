#!/usr/bin/env python3
"""Build the reconciliation quote cache: fetch live Polymarket MarketViews.

Event-grouped by default so cross-market (mutual-exclusion / exhaustive)
structural relations are populated. Requires network (runs on your machine).

Usage:
  python scripts/build_quote_cache.py --limit 1200                  # >=1000 markets
  python scripts/build_quote_cache.py --limit 1200 --flat           # top-N feed
  python scripts/build_quote_cache.py --limit 300 --fetch-book      # + order books (slow)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from marketclip.reconcile.quote_cache import fetch_quote_cache, read_views  # noqa: E402


def _coerce_closed(v):
    if v is None or v == "null":
        return None
    return str(v).lower() in ("true", "1", "yes")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch Polymarket quotes for reconciliation")
    ap.add_argument("--out-dir", default="data/cache")
    ap.add_argument("--limit", type=int, default=1200, help="max markets to cache")
    ap.add_argument("--closed", default="false", help="true|false|null")
    ap.add_argument("--min-volume", type=float, default=0.0)
    ap.add_argument("--min-event-markets", type=int, default=2)
    ap.add_argument("--flat", action="store_true", help="use flat top-N feed instead of event grouping")
    ap.add_argument("--fetch-book", action="store_true", help="snapshot order books (slow: 1 req/token)")
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    n, vpath, epath = fetch_quote_cache(
        out_dir=args.out_dir,
        limit=args.limit,
        closed=_coerce_closed(args.closed),
        min_volume=args.min_volume,
        fetch_book=args.fetch_book,
        refresh=args.refresh,
        by_events=not args.flat,
        min_event_markets=args.min_event_markets,
    )
    sample = next(read_views(vpath), None)
    print(f"\nDone. {n} market views at {vpath}")
    if sample is not None:
        print(f"Example: [{sample.market_id}] {sample.question[:70]!r}")
        print(f"  event={sample.event_title[:40]!r} negRisk={sample.neg_risk} "
              f"tokens={[(t.outcome, round(t.quote.mid, 3)) for t in sample.tokens]}")


if __name__ == "__main__":
    main()
