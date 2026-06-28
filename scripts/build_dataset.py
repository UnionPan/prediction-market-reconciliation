#!/usr/bin/env python3
"""Build the MarketCLIP dataset: fetch from Polymarket, cache to jsonl.

Usage:
    python scripts/build_dataset.py --config configs/data.yaml
    python scripts/build_dataset.py --limit 200 --min-volume 10000 --closed false

Run from the repo root. Requires network access (runs on your machine, not the
sandbox).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# allow running without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from marketclip.data.fetch import fetch_polymarket, load_config, read_jsonl  # noqa: E402


def _coerce_closed(v):
    if v is None or v == "null":
        return None
    if isinstance(v, bool):
        return v
    return str(v).lower() in ("true", "1", "yes")


def main():
    ap = argparse.ArgumentParser(description="Fetch Polymarket data for MarketCLIP")
    ap.add_argument("--config", default=None, help="path to data.yaml")
    ap.add_argument("--out", default="data/cache/polymarket.jsonl")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--closed", default=None, help="true|false|null")
    ap.add_argument("--order", default="volume")
    ap.add_argument("--min-volume", type=float, default=0.0)
    ap.add_argument("--interval", default="max")
    ap.add_argument("--fidelity", type=int, default=60)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    # config defaults, overridable by CLI
    cfg = load_config(args.config) if args.config else {}
    fc = cfg.get("fetch", {})
    cache = cfg.get("cache", {})

    out = args.out
    if args.config and "dir" in cache:
        out = str(Path(cache["dir"]) / "polymarket.jsonl")

    n = fetch_polymarket(
        out_path=out,
        limit=args.limit if args.config is None else fc.get("limit", args.limit),
        closed=_coerce_closed(args.closed if args.config is None else fc.get("closed")),
        order=args.order if args.config is None else fc.get("order", args.order),
        ascending=fc.get("ascending", False),
        min_volume=args.min_volume if args.config is None else fc.get("min_volume", args.min_volume),
        interval=args.interval if args.config is None else fc.get("interval", args.interval),
        fidelity=args.fidelity if args.config is None else fc.get("fidelity", args.fidelity),
        refresh=args.refresh or cache.get("refresh", False),
    )

    # quick summary
    sample = next(read_jsonl(out), None)
    print(f"\nDone. {n} records at {out}")
    if sample is not None:
        print(f"Example: [{sample.market_id}] {sample.question[:80]!r}")
        print(f"  tags={sample.tags[:5]} | points={len(sample.history)} "
              f"| vol={sample.volume:.0f} | liq={sample.liquidity:.0f}")


if __name__ == "__main__":
    main()
