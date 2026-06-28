#!/usr/bin/env python3
"""Reconcile cached *live* Polymarket quotes and save real metrics + plots.

Reads the MarketView cache (built by build_quote_cache / fetch_quote_cache),
derives structural relations (complement + negRisk event partitions), then runs
the independent / local / global regimes and records, against the structural
constraint set:
  * constraint-violation count + magnitude before/after
  * executable arbitrage gap (midpoint and spread-adjusted) before/after
  * price distortion introduced
  * per-subproblem solver latency

There is no ground truth here (live markets), so recovery error is not reported.

Usage:
  python scripts/run_live_experiment.py --cache data/cache --name live
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from marketclip.reconcile.quote_cache import read_views, read_events  # noqa: E402
from marketclip.reconcile.relations.structural import structural_relations  # noqa: E402
from marketclip.reconcile.constraints import system_from_relations  # noqa: E402
from marketclip.reconcile.feasibility import evaluate_violations  # noqa: E402
from marketclip.reconcile.metrics import executable_arbitrage_gap, price_distortion  # noqa: E402
from marketclip.reconcile.pipeline import reconcile  # noqa: E402
from marketclip.reconcile.projection import liquidity_reliability_weights  # noqa: E402


def _percentiles(times: list[float]) -> dict:
    if not times:
        return {"p50": None, "p95": None, "max": None, "n": 0}
    return {"p50": float(np.percentile(times, 50)), "p95": float(np.percentile(times, 95)),
            "max": float(max(times)), "n": len(times)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--name", default="live")
    ap.add_argument("--out-root", default="data/experiments")
    ap.add_argument("--coverage", type=float, default=0.9,
                    help="exhaustive_min_coverage for event partitions")
    args = ap.parse_args()

    cache = Path(args.cache)
    views = list(read_views(cache / "quotes.jsonl"))
    events = read_events(cache / "events.jsonl")
    rels = structural_relations(views, events, exhaustive_min_coverage=args.coverage)

    observed = {t.token_id: t.quote.mid for v in views for t in v.tokens}
    liq = {t.token_id: v.liquidity for v in views for t in v.tokens}
    spr = {t.token_id: (t.quote.spread if t.quote.spread is not None else 0.02)
           for v in views for t in v.tokens}
    weights = liquidity_reliability_weights(liq, spr, keys=list(observed.keys()))

    eval_system = system_from_relations(rels)
    obs_vec = eval_system.index.vector(observed)
    before = evaluate_violations(eval_system, obs_vec)
    arb_before = executable_arbitrage_gap(eval_system, obs_vec, spr)
    rtype_counts = Counter(r.rtype.value for r in rels)

    results = {}
    for regime in ["independent", "local", "global"]:
        t0 = time.time()
        out = reconcile(observed, rels, regime=regime, weights=weights)
        wall = time.time() - t0
        star_vec = eval_system.index.vector(out.p_star)
        after = evaluate_violations(eval_system, star_vec)
        arb_after = executable_arbitrage_gap(eval_system, star_vec, spr)
        dist = price_distortion(star_vec, obs_vec)
        results[regime] = {
            "viol_after": after.to_dict(),
            "arb_after": arb_after,
            "distortion": dist,
            "n_nodes_moved": out.n_nodes_moved,
            "n_components": out.n_components,
            "wall_time_s": wall,
            "subproblem_latency_s": _percentiles(out.solve_times),
        }

    metrics = {
        "config": {"name": args.name, "coverage": args.coverage,
                   "n_views": len(views), "n_events": len(events)},
        "graph": {
            "n_nodes": eval_system.n_nodes,
            "n_constraints": eval_system.n_ineq + eval_system.n_eq,
            "relation_types": dict(rtype_counts),
        },
        "before": {"violations": before.to_dict(), "arb": arb_before},
        "regimes": results,
    }
    out_dir = Path(args.out_root) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # plot: violation + arb before vs after (global)
    g = results["global"]
    labels = ["violation Σ", "arb (mid)", "arb (exec)"]
    bvals = [before.total_magnitude, arb_before["arb_gap_mid"], arb_before["arb_gap_exec"]]
    avals = [g["viol_after"]["total_magnitude"], g["arb_after"]["arb_gap_mid"], g["arb_after"]["arb_gap_exec"]]
    x = np.arange(len(labels)); w = 0.38
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(x - w / 2, bvals, w, label="before", color="#e45756")
    ax.bar(x + w / 2, avals, w, label="after (global)", color="#4c78a8")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_title(f"Live reconciliation ({len(views)} markets, {eval_system.n_eq + eval_system.n_ineq} constraints)")
    ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "live_before_after.png", dpi=120); plt.close(fig)

    print(f"[live] {len(views)} markets, {eval_system.n_nodes} nodes, "
          f"{eval_system.n_ineq + eval_system.n_eq} constraints, relations={dict(rtype_counts)}")
    print(f"  violation  before={before.total_magnitude:.3f} ({before.n_violations} viol) "
          f"-> global after={g['viol_after']['total_magnitude']:.2e}")
    print(f"  arb (mid)  before={arb_before['arb_gap_mid']:.3f} -> after={g['arb_after']['arb_gap_mid']:.2e}")
    print(f"  arb (exec) before={arb_before['arb_gap_exec']:.3f} -> after={g['arb_after']['arb_gap_exec']:.2e}")
    print(f"  distortion(global) L2={g['distortion']['distortion_l2']:.3f} "
          f"max={g['distortion']['distortion_max']:.3f}  nodes_moved={g['n_nodes_moved']}")
    print(f"  local latency p50/p95 (ms)={results['local']['subproblem_latency_s']['p50']*1e3:.2f}/"
          f"{results['local']['subproblem_latency_s']['p95']*1e3:.2f}")
    print(f"  -> {out_dir}/metrics.json")


if __name__ == "__main__":
    main()
