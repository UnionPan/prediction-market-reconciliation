#!/usr/bin/env python3
"""Load a cached jsonl shard, build the Dataset, and print batch shapes.

Usage:
    python scripts/inspect_sample.py --in data/cache/polymarket.jsonl --batch 8
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from marketclip.data.fetch import read_jsonl  # noqa: E402
from marketclip.data.dataset import MarketClipDataset, contrastive_collate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="data/cache/polymarket.jsonl")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--length", type=int, default=128)
    args = ap.parse_args()

    records = list(read_jsonl(args.inp))
    ds = MarketClipDataset(records, series_length=args.length)
    print(f"records (valid): {len(ds)} | channels={ds.n_channels} scalars={ds.n_scalars}")

    items = [ds[i] for i in range(min(args.batch, len(ds)))]
    batch = contrastive_collate(items)  # no tokenizer -> raw text kept
    print("\nBatch tensors:")
    print("  series        ", tuple(batch["series"].shape), batch["series"].dtype)
    print("  series_mask   ", tuple(batch["series_mask"].shape), batch["series_mask"].dtype)
    print("  market_scalars", tuple(batch["market_scalars"].shape), batch["market_scalars"].dtype)
    print("  text[0]       ", repr(batch["text"][0][:120]))


if __name__ == "__main__":
    main()
