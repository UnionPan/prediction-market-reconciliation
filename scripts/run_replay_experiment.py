#!/usr/bin/env python3
"""Historical replay + calibration on resolved Polymarket events.

Fetches resolved negRisk events (clean partitions with known winners), caches
each member's YES price history + outcome, then measures:
  * partition incoherence over each event's life, before vs after reconciliation;
  * Brier score + calibration of raw vs partition-reconciled midpoints against the
    realized outcomes, at several lead fractions.

Usage:
  python scripts/run_replay_experiment.py --max-events 8 --refresh   # fetch + run
  python scripts/run_replay_experiment.py                            # reuse cache
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from marketclip.data.sources.polymarket import _parse_listish  # noqa: E402
from marketclip.reconcile.polymarket_quotes import QuoteClient  # noqa: E402
from marketclip.reconcile.replay import (  # noqa: E402
    ReplayMarket,
    calibration_compare,
    group_by_event,
    read_replay,
    replay_event_timeseries,
    write_replay,
)


def build_replay_cache(out_path, max_events, max_per_event, min_markets, fidelity):
    client = QuoteClient(request_delay=0.2)
    collected: list[ReplayMarket] = []
    n_events = 0
    for e in client.iter_events(limit=300, closed=True, order="volume"):
        if not e.get("negRisk"):
            continue
        mks = e.get("markets", []) or []
        if len(mks) < min_markets:
            continue
        evid, title = str(e.get("id")), e.get("title", "")
        batch: list[ReplayMarket] = []
        for m in mks:
            tids = _parse_listish(m.get("clobTokenIds"))
            ops = _parse_listish(m.get("outcomePrices"))
            if not tids or not ops:
                continue
            try:
                outcome = round(float(ops[0]))
            except (TypeError, ValueError):
                continue
            if outcome not in (0, 1):
                continue
            ytok = str(tids[0])
            try:
                hist = client.price_history(ytok, interval="max", fidelity=fidelity)
            except Exception:
                continue
            if len(hist) < 5:
                continue
            batch.append(ReplayMarket(str(m.get("id")), ytok, evid, title, outcome,
                                      tuple((pp.t, pp.p) for pp in hist)))
            if len(batch) >= max_per_event:
                break
        if len(batch) >= min_markets:
            collected.extend(batch)
            n_events += 1
            print(f"  + event '{title[:40]}' ({len(batch)} markets)")
        if n_events >= max_events:
            break
    write_replay(collected, out_path)
    print(f"cached {len(collected)} replay markets from {n_events} events -> {out_path}")
    return collected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--name", default="replay")
    ap.add_argument("--out-root", default="data/experiments")
    ap.add_argument("--max-events", type=int, default=8)
    ap.add_argument("--max-per-event", type=int, default=30)
    ap.add_argument("--min-markets", type=int, default=5)
    ap.add_argument("--fidelity", type=int, default=1440)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    replay_path = Path(args.cache) / "replay.jsonl"
    if replay_path.exists() and not args.refresh:
        markets = list(read_replay(replay_path))
        print(f"[replay] cache hit: {len(markets)} markets")
    else:
        print("[replay] fetching resolved negRisk events + histories ...")
        t0 = time.time()
        markets = build_replay_cache(replay_path, args.max_events, args.max_per_event,
                                     args.min_markets, args.fidelity)
        print(f"  fetch took {time.time()-t0:.1f}s")

    # time-series replay per event
    ts = [replay_event_timeseries(ms, grid=30) for ms in group_by_event(markets).values()
          if len(ms) >= 2]
    ts = [t for t in ts if t.get("n_steps")]
    agg_before = float(np.mean([t["viol_before_mean"] for t in ts])) if ts else 0.0
    agg_after = float(np.mean([t["viol_after_mean"] for t in ts])) if ts else 0.0

    # calibration at several lead fractions
    cal = {f"frac_{f}": calibration_compare(markets, fraction=f) for f in (0.25, 0.5, 0.75)}

    metrics = {
        "config": {"n_markets": len(markets), "n_events": len(ts)},
        "timeseries": {"viol_before_mean": agg_before, "viol_after_mean": agg_after,
                       "per_event": ts},
        "calibration": cal,
    }
    out_dir = Path(args.out_root) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # reliability diagram (raw vs reconciled) at fraction 0.5
    c = cal["frac_0.5"]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for name, key, color in [("raw", "raw", "#e45756"), ("reconciled", "reconciled", "#4c78a8")]:
        bins = c[key]["calibration"]["bins"]
        xs = [b["mean_pred"] for b in bins if b["count"]]
        ys = [b["frac_pos"] for b in bins if b["count"]]
        ax[0].plot(xs, ys, "o-", label=f"{name} (Brier {c[key]['brier']:.3f})", color=color)
    ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    ax[0].set_xlabel("predicted prob"); ax[0].set_ylabel("realized freq")
    ax[0].set_title("Reliability @ 50% lead"); ax[0].legend(fontsize=8)

    fracs = [0.25, 0.5, 0.75]
    ax[1].plot(fracs, [cal[f"frac_{f}"]["raw"]["brier"] for f in fracs], "o-", label="raw", color="#e45756")
    ax[1].plot(fracs, [cal[f"frac_{f}"]["reconciled"]["brier"] for f in fracs], "s-", label="reconciled", color="#4c78a8")
    ax[1].set_xlabel("lead fraction of event life"); ax[1].set_ylabel("Brier")
    ax[1].set_title("Brier vs lead"); ax[1].legend()
    fig.tight_layout(); fig.savefig(out_dir / "replay_calibration.png", dpi=120); plt.close(fig)

    print(f"[replay] {len(markets)} markets, {len(ts)} events")
    print(f"  partition violation over life: before={agg_before:.3f} -> after(reconciled)={agg_after:.2e}")
    for f in fracs:
        cc = cal[f"frac_{f}"]
        print(f"  lead {int(f*100)}%: Brier raw={cc['raw']['brier']:.4f} "
              f"reconciled={cc['reconciled']['brier']:.4f}  "
              f"ECE raw={cc['raw']['calibration']['ece']:.4f} "
              f"reconciled={cc['reconciled']['calibration']['ece']:.4f}  (n={cc['n_predictions']})")
    print(f"  -> {out_dir}/metrics.json")


if __name__ == "__main__":
    main()
