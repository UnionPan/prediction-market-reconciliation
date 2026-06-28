#!/usr/bin/env python3
"""Out-of-domain evaluation: run the reconciliation pipeline on Kalshi.

Demonstrates the source-agnostic design — the same structural-relation /
constraint / projection / metrics code runs unchanged on a second venue.

Usage:
  python scripts/run_kalshi_ood.py --limit 1000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from marketclip.reconcile.kalshi import KalshiClient, kalshi_event_groups  # noqa: E402
from marketclip.reconcile.relations.structural import structural_relations  # noqa: E402
from marketclip.reconcile.constraints import system_from_relations  # noqa: E402
from marketclip.reconcile.feasibility import evaluate_violations  # noqa: E402
from marketclip.reconcile.metrics import executable_arbitrage_gap, price_distortion  # noqa: E402
from marketclip.reconcile.pipeline import reconcile  # noqa: E402
from marketclip.reconcile.projection import liquidity_reliability_weights  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--name", default="kalshi")
    ap.add_argument("--out-root", default="data/experiments")
    args = ap.parse_args()

    t0 = time.time()
    print("[kalshi] collecting open markets + events ...")
    views = KalshiClient(request_delay=0.25).collect_views(limit=args.limit, status="open")
    events = kalshi_event_groups(views)
    rels = structural_relations(views, events, exhaustive_min_coverage=0.9)
    n_me = sum(1 for e in events.values() if e.neg_risk)
    print(f"  {len(views)} markets, {len(events)} events ({n_me} mutually-exclusive), "
          f"relations={dict(Counter(r.rtype.value for r in rels))} ({time.time()-t0:.1f}s)")

    observed = {t.token_id: t.quote.mid for v in views for t in v.tokens}
    liq = {t.token_id: v.liquidity for v in views for t in v.tokens}
    spr = {t.token_id: (t.quote.spread if t.quote.spread is not None else 0.02)
           for v in views for t in v.tokens}
    weights = liquidity_reliability_weights(liq, spr, keys=list(observed.keys()))
    system = system_from_relations(rels)
    obs_vec = system.index.vector(observed)
    before = evaluate_violations(system, obs_vec)
    arb_b = executable_arbitrage_gap(system, obs_vec, spr)

    out = reconcile(observed, rels, regime="global", weights=weights)
    star_vec = system.index.vector(out.p_star)
    after = evaluate_violations(system, star_vec)
    arb_a = executable_arbitrage_gap(system, star_vec, spr)
    dist = price_distortion(star_vec, obs_vec)

    metrics = {
        "venue": "kalshi",
        "config": {"n_views": len(views), "n_events": len(events), "n_me_events": n_me},
        "graph": {"n_nodes": system.n_nodes, "n_constraints": system.n_ineq + system.n_eq,
                  "relation_types": dict(Counter(r.rtype.value for r in rels))},
        "before": {"violations": before.to_dict(), "arb": arb_b},
        "after_global": {"violations": after.to_dict(), "arb": arb_a, "distortion": dist,
                         "solve_time_s": out.total_solve_time},
    }
    out_dir = Path(args.out_root) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"[kalshi OOD] nodes={system.n_nodes} constraints={system.n_ineq + system.n_eq}")
    print(f"  violation before={before.total_magnitude:.3f} ({before.n_violations}) "
          f"-> after={after.total_magnitude:.2e}")
    print(f"  arb (mid) before={arb_b['arb_gap_mid']:.3f} -> after={arb_a['arb_gap_mid']:.2e}; "
          f"arb (exec) before={arb_b['arb_gap_exec']:.3f}")
    print(f"  distortion L2={dist['distortion_l2']:.3f}  -> {out_dir}/metrics.json")


if __name__ == "__main__":
    main()
