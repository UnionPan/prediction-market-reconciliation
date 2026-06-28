#!/usr/bin/env python3
"""Semantic relation discovery on cached live markets: candidates -> P/R/F1.

Embeds cached MarketViews with a sentence-transformer, retrieves candidate pairs
via FAISS, labels them structurally (same negRisk event = mutually exclusive),
classifies with the heuristic relation classifier, and reports precision / recall
/ F1 for the mutual-exclusion family plus a confidence-threshold sweep. Saves a
labeled validation set (val_pairs.jsonl) for human augmentation of the
implication/composition families.

Usage:
  python scripts/run_semantic_experiment.py --cache data/cache --top-k 10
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

from marketclip.reconcile.quote_cache import read_views  # noqa: E402
from marketclip.reconcile.relations.embed import Embedder  # noqa: E402
from marketclip.reconcile.semantic_eval import (  # noqa: E402
    build_labeled_pairs,
    evaluate_classifier,
    threshold_sweep,
    export_pairs,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--name", default="semantic")
    ap.add_argument("--out-root", default="data/experiments")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--min-sim", type=float, default=0.45)
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = ap.parse_args()

    views = list(read_views(Path(args.cache) / "quotes.jsonl"))
    by_id = {v.market_id: v for v in views}
    print(f"[sem] embedding {len(views)} markets with {args.model} ...")
    t0 = time.time()
    embedder = Embedder(model_name=args.model)
    labeled = build_labeled_pairs(views, embedder=embedder,
                                  top_k=args.top_k, min_similarity=args.min_sim)
    embed_time = time.time() - t0

    n_pos = sum(1 for _, gt in labeled if gt == "mutual_exclusion")
    overall = evaluate_classifier(labeled, by_id, min_confidence=0.0)
    sweep = threshold_sweep(labeled, by_id, thresholds=(0.0, 0.3, 0.5, 0.7, 0.9))

    out_dir = Path(args.out_root) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = export_pairs(labeled)
    with open(out_dir / "val_pairs.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    metrics = {
        "config": {"name": args.name, "model": args.model, "top_k": args.top_k,
                   "min_sim": args.min_sim, "n_markets": len(views),
                   "embed_time_s": embed_time},
        "validation_set": {"n_pairs": len(labeled),
                           "n_mutual_exclusion_pos": n_pos,
                           "n_negative": len(labeled) - n_pos},
        "mutual_exclusion": overall,
        "threshold_sweep": sweep,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    x = [s["min_confidence"] for s in sweep]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(x, [s["precision"] for s in sweep], "o-", label="precision")
    ax.plot(x, [s["recall"] for s in sweep], "s-", label="recall")
    ax.plot(x, [s["f1"] for s in sweep], "^-", label="F1")
    ax.set_xlabel("confidence gate"); ax.set_ylim(0, 1.02)
    ax.set_title(f"Mutual-exclusion discovery ({len(labeled)} pairs)")
    ax.legend(); fig.tight_layout()
    fig.savefig(out_dir / "semantic_prf.png", dpi=120); plt.close(fig)

    print(f"[sem] {len(views)} markets embedded in {embed_time:.1f}s")
    print(f"  validation set: {len(labeled)} candidate pairs "
          f"({n_pos} mutual-exclusion positives, {len(labeled)-n_pos} negatives)")
    print(f"  mutual-exclusion  P={overall['precision']:.3f} R={overall['recall']:.3f} "
          f"F1={overall['f1']:.3f}  (tp={overall['tp']} fp={overall['fp']} fn={overall['fn']})")
    print(f"  -> {out_dir}/metrics.json  +  val_pairs.jsonl ({len(rows)} rows)")


if __name__ == "__main__":
    main()
