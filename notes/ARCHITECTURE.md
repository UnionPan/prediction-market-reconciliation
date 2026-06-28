# Quote Reconciliation — Architecture

Extends the existing **MarketCLIP data pipeline** (`marketclip/data/`, preserved untouched) with a
semantic quote-reconciliation + backtesting layer in a new package `marketclip/reconcile/`.

## Problem

Prediction-market quotes are set per market independently, so logically-related markets can be jointly
incoherent (e.g. "Trump wins" + "Republican wins presidency" priced inconsistently), creating
constraint violations and sometimes executable arbitrage. We:

1. discover relations between markets (structural from the API + semantic from embeddings),
2. encode them as **linear payoff constraints** on outcome probabilities,
3. project the observed midpoint vector onto the feasible polytope (weighted least squares),
4. evaluate how much incoherence/arbitrage is removed vs. the price distortion introduced.

## Core abstraction: prices are probabilities, constraints are linear

Every tradable is an outcome token with midpoint `p ∈ [0,1]` = implied probability. Relations become
**linear** constraints on the price vector `p`:

| Family | Meaning | Linear constraint |
|---|---|---|
| complement (structural, within a binary market) | YES + NO = 1 | `p_yes + p_no = 1` |
| mutual exclusion | A, B cannot both resolve YES | `p_A + p_B ≤ 1` (k-way: `Σ p_i ≤ 1`) |
| implication | A ⟹ B (A YES forces B YES) | `p_A − p_B ≤ 0` |
| composition / exhaustiveness | event partitions outcome space (negRisk) | `Σ_i p_i = 1`; composition `p_A = Σ p_{child}` |

Feasibility = "is `q` (observed mids) inside the polytope `{A p ≤ b, C p = d, 0 ≤ p ≤ 1}`?" → LP.
Projection = `min_p Σ w_i (p_i − q_i)² s.t. constraints` → QP (CVXPY → HiGHS/OSQP/Clarabel).

## Weights (node-level trust)

`w_i = liquidity_weight(i) · reliability(i)`, reliability rising with depth and falling with spread.
High weight ⇒ quote barely moves. Relation **edge confidence** governs membership: only edges above a
confidence threshold (all structural edges + validated semantic edges) become **hard** constraints;
a soft-penalty mode (penalty ∝ confidence) exists for ablations over false edges.

## Reconciliation regimes (compared in evaluation)

1. **independent** — raw quotes, no reconciliation (baseline).
2. **local** — reconcile only high-confidence connected neighborhoods (small QPs).
3. **global** — one QP over the whole graph.

## Provenance / safety

- **structural** relations (complement, negRisk event grouping) come from the Gamma/CLOB API →
  trusted, may be hard constraints directly.
- **semantic** relations (embedding retrieval + classifier/LLM) carry a confidence in `[0,1]` and a
  provenance tag; they only become hard constraints above threshold and after validation against the
  hand-labeled set. (Non-goal: LLM labels as hard constraints without filtering.)

## Module layout (`marketclip/reconcile/`)

```
schema.py        Quote, OutcomeToken, MarketView, EventGroup  (frozen dataclasses)
relations/
  types.py       Relation, RelationType, Provenance, LinearConstraint
  structural.py  relations from complement + event/negRisk grouping
  embed.py       sentence-transformer + FAISS candidate pairs (lazy/optional heavy deps)
  classify.py    heuristic + optional-LLM classifier of the 3 families, confidence
constraints.py   NodeIndex + assemble (A,b,C,d) sparse matrices from relations
graph.py         relation graph, connected components / local neighborhoods (networkx)
feasibility.py   LP feasibility + violation report for a price vector
projection.py    weighted QP projection (global + local); weight functions
arbitrage.py     executable arbitrage gap from order books (beyond midpoint)
metrics.py       violation count/magnitude, price distortion, Brier/calibration
synthetic.py     planted dependency graphs + injected mispricing generator
replay.py        historical Polymarket replay over cached price histories
spreads.py       optional inventory-aware spread adjustment (no live orders)
polymarket_quotes.py  Gamma+CLOB -> MarketView/EventGroup + book snapshots
quote_cache.py   jsonl cache of MarketView snapshots (parallels data/fetch.py)
report.py        assemble metrics + plots into a results report
```

CLI: `scripts/reconcile_cli.py` with subcommands `ingest | relations | reconcile | evaluate | report`.
Config: `configs/reconcile.yaml`. Experiment outputs: `data/experiments/<name>/` (metrics.json, plots, logs).

## Build order (each step ships with deterministic tests)

1. schema → relations/types → constraints → feasibility → projection  (offline QP core)
2. structural relations → synthetic generator → metrics  (proves each relation type)
3. graph neighborhoods → regimes (independent/local/global)
4. embed + classify (heavy deps, lazy)  → hand-labeled validation harness
5. polymarket_quotes + quote_cache (live ingest ≥1000 markets)  → replay
6. spreads (optional) → evaluation experiments → report → CLI wiring

## Definition-of-done tracking

Resume metrics must be read from `data/experiments/*/metrics.json`, never hard-coded.
