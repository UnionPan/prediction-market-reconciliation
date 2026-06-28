# Prediction Market Quote Reconciliation

Detects and repairs **logical incoherence** in prediction-market prices. The
system discovers relations between related contracts, encodes them as linear
payoff constraints, and projects the observed (incoherent) quote vector onto the
feasible set those constraints define — a convex-optimization approach to
cross-market arbitrage detection and coherent quote production.

Built on a Polymarket data pipeline (`marketclip/data/`); the reconciliation
engine lives in `marketclip/reconcile/`.

## The problem

Prediction markets price related questions independently, so their quotes can be
mutually incoherent — e.g. the YES prices of a mutually-exclusive event partition
("who wins the World Cup?") summing to ≠ 1. Each such incoherence is a candidate
arbitrage and a sign the implied probabilities are not a valid distribution.

## What it does

1. **Discovers relations** between markets — *structural* (from the Polymarket
   event / negRisk graph) and *semantic* (sentence-transformer embeddings + FAISS
   candidate retrieval, classified into mutual-exclusion / implication /
   composition with confidence + provenance).
2. **Encodes them as linear payoff constraints** on outcome-token probabilities.
3. **Projects** the observed quote vector onto the feasible polytope — weighted
   least-squares (L2, CLARABEL) or L1 (HiGHS) via CVXPY — i.e. the *minimal* price
   adjustment that restores coherence. Three regimes: independent, local
   (per-neighborhood QPs), and global.

It then reports, from saved metrics: constraint-violation magnitude, executable
arbitrage before/after spreads, price distortion, solver latency/memory, relation
P/R/F1, and Brier/calibration on resolved markets.

## Headline results

*All numbers are read from saved `data/experiments/*/metrics.json`, not planned
values. Full tables in [notes/RESULTS.md](notes/RESULTS.md); design in
[notes/ARCHITECTURE.md](notes/ARCHITECTURE.md).*

- **Live:** 1,226 Polymarket markets, 1,115 structural constraints; reconciliation
  drives total constraint violation 0.477 → ~0 with a max single-market shift of
  0.023.
- **Honest finding:** midpoint incoherence is real (ΣYES per event ≈ 0.95–1.13)
  but **executable arbitrage ≈ 0 once bid/ask spreads are crossed** — no risk-free
  profit; markets are reasonably efficient. No PnL is claimed from midpoint data.
- **Solver:** sub-3 ms for ~250-node graphs (CLARABEL via CVXPY), near-linear scaling.
- **Semantic relation discovery:** mutual-exclusion P 0.727 / R 0.780 / F1 0.753
  on a 9,058-pair structurally-labeled validation set; a confidence gate trades
  recall for precision as designed.
- **Replay / calibration:** resolved liquid markets are already well-calibrated
  (Brier ~0.03) — coherence enforcement is for arbitrage detection, not for
  improving the calibration of already-efficient markets.

## How it works

Every tradable is an outcome token with midpoint `p ∈ [0, 1]` read as an implied
probability. Relations become linear constraints on those probabilities:

- **mutual exclusion / exhaustive partition:** `Σ pᵢ = 1` (negRisk events)
- **complement:** `p_yes + p_no = 1`
- **implication:** `p_a ≤ p_b`
- **composition:** payoff identities across legs

Reconciliation solves `min ‖W(p − q)‖` s.t. the constraints, where `q` is the
observed quote vector and `W` weights by liquidity/reliability. Low-confidence
semantic (or LLM-proposed) edges are **confidence-gated** so they are soft-penalized
or dropped rather than promoted to hard constraints — an ablation shows ungated
false edges monotonically harm recovery.

## Quickstart

```bash
pip install -r requirements.txt

# End-to-end: ingest -> relations -> reconcile -> evaluate
python scripts/reconcile_cli.py ingest --limit 1200   # cache >=1000 live markets
python scripts/reconcile_cli.py relations             # structural (+ --semantic)
python scripts/reconcile_cli.py reconcile --regime global
python scripts/reconcile_cli.py evaluate              # violation / arb / distortion / latency
```

Reproduce the experiments (each writes `data/experiments/<name>/metrics.json`):

```bash
python scripts/run_synthetic_experiment.py   # planted graphs: regimes + ablations
python scripts/run_semantic_experiment.py    # FAISS candidates -> relation P/R/F1
python scripts/run_replay_experiment.py      # resolved-event replay + Brier/calibration
python scripts/run_kalshi_ood.py             # out-of-domain venue (source-agnostic)
```

The semantic stage needs the optional heavy deps (`sentence-transformers`,
`faiss-cpu`); structural reconciliation, synthetic experiments, and all tests run
without them.

## Foundation: the data pipeline (`marketclip/data/`)

The reconciliation layer sits on a source-agnostic Polymarket ingestion +
featurization pipeline. It turns live data into canonical `MarketRecord`s and
aligned `(text, market-series)` pairs ready for CLIP-style (InfoNCE) contrastive
training — two information streams per market:

| Stream | Fields | Source |
|---|---|---|
| **Semantic** | question, description, category, tags | Polymarket **Gamma API** |
| **Market** | price trajectory, volume, liquidity, volatility | Polymarket **CLOB** `/prices-history` |

```
marketclip/
  data/
    schema.py            # MarketRecord / PricePoint — source-agnostic canonical record
    sources/polymarket.py# Gamma + CLOB adapter -> MarketRecord (no auth needed)
    features.py          # price trajectory -> fixed-length multi-channel tensor + scalars
    text.py              # semantic fields -> single text view (+ optional HF tokenizer)
    fetch.py             # fetch -> jsonl cache; read back offline
    dataset.py           # torch Dataset + contrastive collate + DataLoader
  reconcile/             # relations, constraints, feasibility, projection, replay, spreads, ...
configs/data.yaml        # all knobs (limit, interval, series length, channels, ...)
scripts/                 # build_dataset, reconcile_cli, run_*_experiment, ...
tests/                   # offline, deterministic, synthetic
```

**Series channels** (irregular series resampled to fixed length): `price`,
`log_return`, `rolling_vol`, `dt_norm`. **Scalar descriptors** per market:
`log_volume`, `log_liquidity`, `realized_vol`, `price_range`, `mean_price`,
`final_price`, `log_n_points`, `log_duration`. Fetch and train are decoupled
(fetch once to a jsonl cache, train offline); adding Kalshi/Manifold means writing
one adapter under `sources/` that emits `MarketRecord`s. No auth is required for
Polymarket read endpoints (polite delay + 429 backoff built in).

## Tests

```bash
python -m pytest tests/ -q   # 78 pass
```

Deterministic, fully offline on synthetic records — unit tests per relation type
and projection behavior, integration tests for cached records + replay, and an
out-of-domain Kalshi adapter. `tests/conftest.py` sets `KMP_DUPLICATE_LIB_OK` so
faiss + torch coexist in one process.

## Roadmap

Dual encoders (text transformer + time-series encoder) feeding the relation
embedder in place of the sentence-transformer baseline; an LLM hook for richer
implication/composition discovery (gated, never blindly promoted to hard
constraints); and a credible execution simulator before any PnL / fill-rate /
inventory-VaR measurement.

## License

[MIT](LICENSE).
