#!/usr/bin/env python3
"""Run the synthetic reconciliation experiment and save metrics + plots.

Produces deterministic, reproducible results under data/experiments/<name>/:
  metrics.json   all aggregates (regime comparison, scaling, ablations) + config
  *.png          regime comparison, latency-vs-size, ablation curves

Usage:
  python scripts/run_synthetic_experiment.py            # default config
  python scripts/run_synthetic_experiment.py --seeds 40 --name synthetic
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

from marketclip.reconcile.experiments import (  # noqa: E402
    run_regime_comparison,
    run_density_scaling,
    run_false_edge_ablation,
    run_threshold_ablation,
    run_liquidity_weight_ablation,
)


def _plot_regimes(comp: dict, out: Path) -> None:
    regimes = ["independent", "local", "global"]
    viol = [comp[r]["viol_after"]["mean"] for r in regimes]
    dist = [comp[r]["distortion_l2"]["mean"] for r in regimes]
    base = comp["_baseline"]["viol_before"]["mean"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].bar(regimes, viol, color=["#888", "#4c78a8", "#e45756"])
    ax[0].axhline(base, ls="--", c="k", lw=1, label=f"baseline {base:.3f}")
    ax[0].set_title("Constraint violation (after)")
    ax[0].set_ylabel("Σ|violation|"); ax[0].legend(fontsize=8)
    ax[1].bar(regimes, dist, color=["#888", "#4c78a8", "#e45756"])
    ax[1].set_title("Price distortion introduced"); ax[1].set_ylabel("||p*-q||₂")
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


def _plot_scaling(scaling: list, out: Path) -> None:
    n = [r["n_nodes"] for r in scaling]
    p50 = [r["latency_s"]["p50"] * 1e3 for r in scaling]
    p95 = [r["latency_s"]["p95"] * 1e3 for r in scaling]
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(n, p50, "o-", label="p50")
    ax.plot(n, p95, "s--", label="p95")
    ax.set_xlabel("nodes (graph size)"); ax.set_ylabel("solve latency (ms)")
    ax.set_title("Solver latency vs graph size"); ax.legend()
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


def _plot_threshold(thr: list, out: Path) -> None:
    x = [r["min_confidence"] for r in thr]
    rec = [r["recovery_star_l2"]["mean"] for r in thr]
    dist = [r["distortion_l2"]["mean"] for r in thr]
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(x, rec, "o-", label="recovery error (lower=better)")
    ax.plot(x, dist, "s--", label="distortion")
    ax.set_xlabel("confidence gate (false edges @0.6)")
    ax.set_title("Confidence-threshold ablation"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="synthetic")
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--out-root", default="data/experiments")
    args = ap.parse_args()

    seeds = list(range(args.seeds))
    t0 = time.time()
    print(f"[exp] regime comparison over {len(seeds)} seeds ...")
    comparison = run_regime_comparison(seeds)

    print("[exp] density scaling ...")
    scaling = run_density_scaling(sizes=[2, 4, 8, 16, 32], seeds_per_size=5)

    print("[exp] false-edge ablation ...")
    false_edges = run_false_edge_ablation(seeds[:20], n_false_values=[0, 2, 4, 8, 16])

    print("[exp] confidence-threshold ablation ...")
    thresholds = run_threshold_ablation(seeds[:20], thresholds=[0.0, 0.3, 0.5, 0.7, 0.9])

    print("[exp] liquidity-weight ablation ...")
    liq_weights = run_liquidity_weight_ablation(seeds)

    elapsed = time.time() - t0
    out_dir = Path(args.out_root) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "config": {"name": args.name, "n_seeds": args.seeds, "objective": "l2",
                   "elapsed_s": elapsed},
        "regime_comparison": comparison,
        "density_scaling": scaling,
        "ablation_false_edges": false_edges,
        "ablation_threshold": thresholds,
        "ablation_liquidity_weights": liq_weights,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    _plot_regimes(comparison, out_dir / "regimes.png")
    _plot_scaling(scaling, out_dir / "latency_scaling.png")
    _plot_threshold(thresholds, out_dir / "threshold_ablation.png")

    g = comparison["global"]; b = comparison["_baseline"]
    print(f"\n[exp] done in {elapsed:.1f}s -> {out_dir}/metrics.json")
    print(f"  baseline violation (mean) : {b['viol_before']['mean']:.4f}")
    print(f"  global   violation (mean) : {g['viol_after']['mean']:.2e}")
    print(f"  global   distortion  L2   : {g['distortion_l2']['mean']:.4f}")
    print(f"  global   recovery improve : {g['recovery_improvement']['mean']:.4f}")
    print(f"  solve latency p50/p95 (ms): {g['solve_latency_s']['p50']*1e3:.2f} / "
          f"{g['solve_latency_s']['p95']*1e3:.2f}")


if __name__ == "__main__":
    main()
