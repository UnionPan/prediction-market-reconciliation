"""Shared fixtures: synthetic MarketRecords so tests need no network."""
import os

# faiss and torch each bundle an OpenMP runtime; loading both in one process
# (semantic tests use faiss, the dataset collate test uses torch) aborts with a
# duplicate-libomp fatal error on macOS. This is the documented workaround and
# must be set before either library is imported.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import math
import random

import pytest

from marketclip.data.schema import MarketRecord, PricePoint


def make_synthetic_record(seed: int = 0, n_points: int = 50, irregular: bool = True) -> MarketRecord:
    rng = random.Random(seed)
    t0 = 1_700_000_000
    p = rng.uniform(0.2, 0.8)
    history = []
    t = t0
    for i in range(n_points):
        p = min(max(p + rng.gauss(0, 0.03), 0.01), 0.99)
        history.append(PricePoint(t=t, p=p))
        step = rng.randint(1800, 7200) if irregular else 3600
        t += step
    return MarketRecord(
        market_id=f"mkt-{seed}",
        token_id=f"tok-{seed}",
        outcome="Yes",
        question=f"Will event {seed} happen by 2026?",
        description="Resolves YES if the official source confirms the outcome.",
        category="Politics",
        tags=["election", "us-politics"],
        history=history,
        volume=rng.uniform(1e4, 1e6),
        liquidity=rng.uniform(1e3, 1e5),
        last_price=p,
        start_ts=t0,
        end_ts=t,
        closed=False,
    )


@pytest.fixture
def synthetic_records():
    return [make_synthetic_record(seed=s, n_points=rng) for s, rng in
            zip(range(8), [50, 30, 5, 100, 2, 64, 12, 80])]
