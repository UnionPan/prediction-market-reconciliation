"""Orchestrate pulling a dataset to disk and reading it back.

Records are stored as line-delimited JSON (.jsonl) shards under the cache dir so
the network fetch and the model training loop are fully decoupled: fetch once,
train many times offline.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Iterator, Optional

from .schema import MarketRecord
from .sources import PolymarketClient


def write_jsonl(records: Iterable[MarketRecord], path: str | os.PathLike) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(rec.to_json() + "\n")
            n += 1
    return n


def read_jsonl(path: str | os.PathLike) -> Iterator[MarketRecord]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield MarketRecord.from_json(line)


def fetch_polymarket(
    out_path: str | os.PathLike,
    limit: int = 500,
    closed: Optional[bool] = None,
    order: str = "volume",
    ascending: bool = False,
    min_volume: float = 0.0,
    interval: str = "max",
    fidelity: int = 60,
    refresh: bool = False,
) -> int:
    """Fetch markets + price histories and persist them as a jsonl shard.

    Returns the number of records written. Skips fetching if the file already
    exists and `refresh` is False.
    """
    out_path = Path(out_path)
    if out_path.exists() and not refresh:
        existing = sum(1 for _ in read_jsonl(out_path))
        print(f"[fetch] cache hit: {out_path} ({existing} records). Use refresh=True to re-fetch.")
        return existing

    client = PolymarketClient()
    records = client.collect(
        limit=limit,
        closed=closed,
        order=order,
        ascending=ascending,
        min_volume=min_volume,
        interval=interval,
        fidelity=fidelity,
    )
    n = write_jsonl(records, out_path)
    print(f"[fetch] wrote {n} records -> {out_path}")
    return n


def load_config(path: str | os.PathLike) -> dict:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
