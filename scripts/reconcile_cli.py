#!/usr/bin/env python3
"""Unified end-to-end CLI: ingest -> relations -> reconcile -> evaluate.

Subcommands
-----------
  ingest      fetch + cache live MarketViews (event-grouped)         [network]
  relations   derive structural (+ optional semantic) relations -> relations.jsonl
  reconcile   project cached quotes onto the feasible set -> repaired.jsonl
  evaluate    live violation/arb/distortion/latency metrics -> metrics.json
  synthetic   run the synthetic experiment (offline)
  semantic    run the semantic relation-discovery experiment

Examples
--------
  python scripts/reconcile_cli.py ingest --limit 1200
  python scripts/reconcile_cli.py relations --semantic
  python scripts/reconcile_cli.py reconcile --regime global
  python scripts/reconcile_cli.py evaluate
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from marketclip.reconcile.quote_cache import fetch_quote_cache, read_views, read_events  # noqa: E402
from marketclip.reconcile.relations.structural import structural_relations  # noqa: E402
from marketclip.reconcile.relations.types import Relation  # noqa: E402
from marketclip.reconcile.pipeline import reconcile  # noqa: E402
from marketclip.reconcile.projection import liquidity_reliability_weights  # noqa: E402


def _load_relations(path: Path) -> list[Relation]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(Relation.from_dict(json.loads(line)))
    return out


def cmd_ingest(args):
    n, vp, ep = fetch_quote_cache(
        out_dir=args.cache, limit=args.limit, closed=False,
        by_events=not args.flat, fetch_book=args.fetch_book, refresh=args.refresh,
    )
    print(f"ingested {n} views -> {vp}")


def cmd_relations(args):
    cache = Path(args.cache)
    views = list(read_views(cache / "quotes.jsonl"))
    events = read_events(cache / "events.jsonl") if (cache / "events.jsonl").exists() else None
    rels = structural_relations(views, events, exhaustive_min_coverage=args.coverage)
    if args.semantic:
        from marketclip.reconcile.relations.embed import Embedder, candidate_pairs
        from marketclip.reconcile.relations.classify import classify_candidates
        by_id = {v.market_id: v for v in views}
        pairs = candidate_pairs(views, embedder=Embedder(), top_k=args.top_k,
                                min_similarity=args.min_sim, cross_event_only=True)
        labeled = classify_candidates(pairs, by_id, min_confidence=args.min_conf)
        for p, c in labeled:
            r = c.to_relation(p.node_a, p.node_b)
            if r is not None:
                rels.append(r)
        print(f"  + {len(labeled)} semantic relations (conf >= {args.min_conf})")
    out = cache / "relations.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rels:
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"wrote {len(rels)} relations -> {out}  {dict(Counter(r.rtype.value for r in rels))}")


def cmd_reconcile(args):
    cache = Path(args.cache)
    views = list(read_views(cache / "quotes.jsonl"))
    rel_path = cache / "relations.jsonl"
    if rel_path.exists():
        rels = _load_relations(rel_path)
    else:
        events = read_events(cache / "events.jsonl") if (cache / "events.jsonl").exists() else None
        rels = structural_relations(views, events)
    observed = {t.token_id: t.quote.mid for v in views for t in v.tokens}
    liq = {t.token_id: v.liquidity for v in views for t in v.tokens}
    spr = {t.token_id: (t.quote.spread or 0.02) for v in views for t in v.tokens}
    weights = liquidity_reliability_weights(liq, spr, keys=list(observed.keys()))
    out = reconcile(observed, rels, regime=args.regime, weights=weights,
                    min_confidence=args.min_conf)
    exp = Path(args.out_root) / args.name
    exp.mkdir(parents=True, exist_ok=True)
    rep = exp / "repaired.jsonl"
    moved = 0
    with open(rep, "w", encoding="utf-8") as f:
        for tid, p0 in observed.items():
            p1 = out.p_star[tid]
            if abs(p1 - p0) > 1e-6:
                moved += 1
            f.write(json.dumps({"token_id": tid, "observed": p0, "repaired": p1}) + "\n")
    print(f"[{args.regime}] reconciled {len(observed)} quotes ({moved} moved), "
          f"distortion_l2={out.total_distortion_l2:.3f}, "
          f"solve_time={out.total_solve_time*1e3:.1f}ms -> {rep}")


def cmd_evaluate(args):
    import runpy
    sys.argv = ["run_live_experiment.py", "--cache", args.cache, "--name", args.name]
    runpy.run_path(str(Path(__file__).with_name("run_live_experiment.py")), run_name="__main__")


def cmd_synthetic(args):
    import runpy
    sys.argv = ["run_synthetic_experiment.py", "--seeds", str(args.seeds)]
    runpy.run_path(str(Path(__file__).with_name("run_synthetic_experiment.py")), run_name="__main__")


def cmd_semantic(args):
    import runpy
    sys.argv = ["run_semantic_experiment.py", "--cache", args.cache]
    runpy.run_path(str(Path(__file__).with_name("run_semantic_experiment.py")), run_name="__main__")


def main():
    ap = argparse.ArgumentParser(description="Quote reconciliation pipeline")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--out-root", default="data/experiments")
    ap.add_argument("--name", default="live")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest"); p.add_argument("--limit", type=int, default=1200)
    p.add_argument("--flat", action="store_true"); p.add_argument("--fetch-book", action="store_true")
    p.add_argument("--refresh", action="store_true"); p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("relations"); p.add_argument("--coverage", type=float, default=0.9)
    p.add_argument("--semantic", action="store_true"); p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--min-sim", type=float, default=0.55); p.add_argument("--min-conf", type=float, default=0.7)
    p.set_defaults(func=cmd_relations)

    p = sub.add_parser("reconcile"); p.add_argument("--regime", default="global",
                                                    choices=["independent", "local", "global"])
    p.add_argument("--min-conf", type=float, default=0.0); p.set_defaults(func=cmd_reconcile)

    p = sub.add_parser("evaluate"); p.set_defaults(func=cmd_evaluate)
    p = sub.add_parser("synthetic"); p.add_argument("--seeds", type=int, default=40); p.set_defaults(func=cmd_synthetic)
    p = sub.add_parser("semantic"); p.set_defaults(func=cmd_semantic)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
