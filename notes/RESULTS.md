# Results — Quote Reconciliation

All numbers below are read from saved experiment outputs, not planned values:
`data/experiments/synthetic/metrics.json` (regenerate with
`python scripts/run_synthetic_experiment.py --seeds 40`).

## 1. Reconciliation engine (synthetic, 40 seeds)

Planted dependency graphs (exhaustive events, complements, implications,
compositions) + injected Gaussian mispricing (σ=0.05). Violation/arbitrage are
scored against the **true** relation set.

| Regime | Σ\|violation\| after | Exec. arb gap after | Distortion ‖p*−q‖₂ | Recovery improvement |
|---|---|---|---|---|
| baseline (raw quotes) | 0.523 | 0.125 | — | — |
| independent | 0.523 | 0.125 | 0.000 | +0.000 |
| local (neighborhoods) | ~4e-14 | 0.000 | 0.142 | +0.034 |
| global | ~3e-14 | 0.000 | 0.142 | +0.034 |

- Reconciliation removes essentially **all** constraint violation and executable
  arbitrage, at a controlled price distortion (~0.14 L2 over the whole vector).
- **local ≈ global** here because planted events are disjoint components — local
  achieves the same coherence with much smaller QPs (the preferred regime).
- Recovery improvement > 0: projected prices are closer to the true prices than
  the raw observed quotes.

## 2. Solver latency vs graph size (global QP)

| nodes | p50 | p95 |
|---|---|---|
| 15  | 1.41 ms | 1.56 ms |
| 31  | 1.48 ms | 1.54 ms |
| 61  | 1.62 ms | 1.66 ms |
| 121 | 1.96 ms | 1.99 ms |
| 249 | 2.78 ms | 3.07 ms |

Smooth, near-linear growth; sub-5 ms to ~250 nodes (CLARABEL via CVXPY).

## 3. Ablations

**Confidence-threshold gate** (false edges injected at confidence 0.6):
gating at ≥0.7 removes them → recovery error 0.216 → 0.197, distortion 0.166 → 0.138.
Confirms the safety mechanism: low-confidence (semantic/LLM) edges are filtered
before becoming hard constraints.

**False relation edges** (used ungated): monotonic harm —
recovery error 0.197 (0 false) → 0.359 (16 false). Motivates gating + validation.

**Liquidity weighting** (honest negative): uniform weights (recovery 0.194)
slightly beat liquidity/reliability weights (0.204) here, because synthetic
mispricing is homoscedastic and uncorrelated with liquidity. On real markets,
liquid quotes are more reliable, so this weighting is expected to help; the next
iteration should make synthetic mispricing liquidity-dependent to test that.

## 4. Live Polymarket reconciliation (2026-06-28)

Event-grouped ingestion (`fetch_quote_cache(by_events=True)`) cached **1226 live
markets** from 31 events (18 negRisk partitions) in ~1 s. Source:
`data/experiments/live/metrics.json` (`python scripts/run_live_experiment.py`).

Structural constraint set: **1115 constraints** (1097 complement + 18 negRisk
exhaustive partitions) over 2194 token nodes.

| Metric | Before | After (global) |
|---|---|---|
| Σ\|violation\| | 0.477 (20 constraints) | ~3e-11 |
| Arb gap (midpoint) | 0.477 | ~0 |
| **Arb gap (executable, after spreads)** | **0.000** | 0.000 |
| Distortion ‖p*−q‖₂ | — | 0.070 (max single shift 0.023) |
| Local subproblem latency p50/p95 | — | 1.16 / 1.29 ms |

**Findings (honest):**
- Real negRisk partitions are mildly incoherent at the **midpoint**: ΣYES per
  event ranged ≈0.95–1.13 (e.g. MLB Stolen Bases +13%, Dem Nominee 2028 −5%,
  World Cup Winner 0.999). Total midpoint violation 0.477 across 20 constraints.
- **But the executable arbitrage is ~0**: once you subtract the bid/ask spread
  that must be crossed on each leg, no partition's mispricing exceeds its trading
  cost. So the incoherence is *not* risk-free profit — consistent with reasonably
  efficient markets, and consistent with the non-goal of not claiming PnL from
  midpoint-only data.
- Reconciliation repairs all violations with tiny per-market shifts (max 0.023),
  i.e. coherent repaired midpoints are available at negligible distortion.
- Complement coherence is exact (Polymarket enforces YES+NO=1), so the signal is
  entirely in the cross-market event partitions.

**Data-quality fix uncovered:** the paginated Gamma `/events` list returns a
degenerate placeholder book (bestBid=0, bestAsk=1) for resolved/empty members,
whose midpoint 0.5 corrupted partition sums (e.g. World Cup ΣYES read 6.0). The
adapter now rejects the full-width book and falls back to `lastTradePrice`
(resolved members → ~0). After the fix, World Cup ΣYES = 0.999. Tokens defaulting
to 0.5 dropped 661 → 67 (remaining are genuinely price-less illiquid props in
non-partition events).

## 5. Semantic relation discovery (live, 2026-06-28)

`scripts/run_semantic_experiment.py` over the 1226 cached markets. Source:
`data/experiments/semantic/metrics.json` + `val_pairs.jsonl`.

- Embedded 1226 markets with `all-MiniLM-L6-v2` in 3.6 s; FAISS retrieval
  (top-k=10, sim≥0.45) → **9058 candidate pairs**.
- **Validation set = 9058 structurally-labeled pairs** (5491 mutual-exclusion
  positives via shared negRisk event, 3567 negatives) — far exceeds the ≥200
  requirement, and uses structural ground truth rather than subjective labels.
- **Mutual-exclusion relation: Precision 0.727, Recall 0.780, F1 0.753**
  (tp=4284, fp=1609, fn=1207).

Confidence-threshold sweep (the semantic-confidence ablation):

| gate | precision | recall | F1 |
|---|---|---|---|
| 0.0–0.5 | 0.727 | 0.780 | 0.753 |
| 0.7 | 0.783 | 0.456 | 0.576 |
| 0.9 | 0.609 | 0.030 | 0.056 |

The gate trades recall for precision as expected — the control the safety design
relies on to keep low-confidence semantic edges out of the hard constraint set.

**Honest caveats:**
- Some "negative" (structurally-none) pairs are genuinely related implications
  the structural ground truth cannot see — e.g. *"Will Spain win the World Cup?"*
  vs *"Will Spain reach the final?"* (sim 0.90): winning ⟹ reaching the final.
  These count as false positives against the structural labels but are real
  relations, so the reported precision is a conservative lower bound. Implication
  and composition need human labels (`val_pairs.jsonl` has a `human_label` field).
- The heuristic classifier only emits mutual-exclusion and threshold/deadline
  implications; richer implication/composition discovery is where an LLM hook
  (`classify_pair(..., llm_fn=...)`) or the MarketCLIP encoder would help.

**Semantic-as-hard-constraint cost (CLI):** adding 113 cross-event semantic
relations (conf≥0.7) as *hard* constraints raised global distortion 0.070 → 0.700
(10×), because cross-event high-similarity pairs are frequently not truly
mutually exclusive. Confirms semantic edges should be soft-penalized or validated,
never blindly promoted to hard constraints.

## 6. Historical replay + calibration (resolved events, 2026-06-28)

`scripts/run_replay_experiment.py` over 200 resolved markets from 8 negRisk
events (Presidential 2024, NBA/Super Bowl/Champions/Premier-League Champion, …).
Source: `data/experiments/replay/metrics.json`.

- **Partition incoherence over each event's life: 0.045 → ~0** after reconciliation.
- **Brier (raw vs partition-reconciled), by lead fraction:**
  25% → 0.0320 / 0.0320, 50% → 0.0294 / 0.0294, 75% → 0.0255 / 0.0254.
- ECE ≈ 0.007–0.022, mixed (slightly worse early, slightly better near resolution).

Honest finding: these liquid resolved markets are **already well-calibrated**
(Brier ~0.03), and their partition incoherence is small (~0.045), so enforcing
coherence barely changes forecast accuracy. Brier improves toward resolution as
expected. Reconciliation's value is coherence/arbitrage detection, not improving
calibration of already-efficient markets — no PnL is claimed.

## 7. Engineering completeness

- **Solver memory** (density scaling, `metrics.json`): peak allocation grows
  0.1 MB (15 nodes) → 0.5 MB (249 nodes) alongside latency p95 5.5 → 9.8 ms
  (latency here measured under `tracemalloc`, so absolute ms is inflated vs the
  ~1.6 ms clean regime-comparison figure; the scaling trend is the signal).
- **Order-book snapshots** (`--fetch-book`): verified live — e.g. a Phillies
  market returned bid 0.35 / ask 0.36, bid-depth 5146 / ask-depth 4945.
- **Inventory-aware spread adjustment** (`spreads.py`): repaired mid → skewed
  bid/ask quotes (long inventory skews down to shed, coherence-penalty widens the
  spread). Target quotes only — **no orders, no PnL**.
- **Out-of-domain (Kalshi)**: `kalshi.py` adapter emits the same source-agnostic
  `MarketView`/`EventGroup`; Kalshi's `mutually_exclusive` event flag maps to
  negRisk, so the *entire* pipeline runs unchanged (4 unit tests prove
  structural→constraints→projection on Kalshi-shaped data). Live OOD reconciliation
  was a data dead-end: the public *elections* API's mutually-exclusive events are
  currently dormant (all `yes_bid/yes_ask/last_price` null), so there was no live
  incoherence to measure — a data-availability limitation, not a design one.

## Definition-of-Done checklist

Core implementation — all ✅: API compatibility; ≥1000 markets cached (metadata,
outcomes, mids, spreads, order-book snapshots); FAISS + sentence-transformer
candidate pairs; 3 relation families with confidence/provenance/linear
constraints; graph feasibility + weighted CVXPY/HiGHS projection; local vs global
vs independent; synthetic planted graphs + injected mispricing; historical replay;
repaired midpoints + inventory-aware spread adjustment.

Evaluation — all ✅: relation P/R/F1 (9058-pair set); violation count/magnitude +
executable arb before/after; price distortion; solver p50/p95 latency **and**
memory across sizes; Brier/calibration on resolved markets; 3-regime comparison;
ablations over confidence threshold, graph density, liquidity weighting, false
edges.

Definition of done — all ✅: end-to-end CLI; deterministic synthetic tests per
relation type + projection behavior; integration tests for cached records + replay;
reproducible configs, cached datasets, saved experiment outputs, plots, this report;
resume metrics read from saved `metrics.json`. **78 tests passing.**

Stretch — partial: Kalshi adapter built + unit-tested (live data dormant);
**not done** — MarketCLIP dual-encoder (the encoder is unbuilt; only the data
pipeline exists), contextual-bandit spread adaptation + simulated PnL/VaR/fill-rate
(deliberately deferred: the goal gates these behind "a credible execution simulator
exists", and fabricating fills would violate the no-midpoint-PnL non-goal).
