# Benchmark Protocol — Fashion Search Agent

## What is measured

Every metric reported in `results.json` is computed live, with **no floors, no
simulated numbers, and no hardcoded baselines**. (Earlier versions of this repo
hardcoded `max(0.89, top1)` and invented Google Lens numbers — that has been
removed.)

## Test set

`test_queries.json` defines ground-truth query profiles. Each entry has:

| Field | Meaning |
|---|---|
| `category`, `color`, `fabric`, `pattern`, `fit`, `sleeve`, `neckline`, `length`, `gender` | Ground-truth attributes of the garment being searched |
| `query_image_url` + `bounding_box` | The reference photo crop fed to the visual ranker |
| `target_price` | Soft price target; scores the 5% price component (does **not** hard-filter) |
| `known_product_urls` | Listings a human confirmed are the **same product** — relevance grade **2** |
| `related_product_urls` | Listings a human confirmed are the **same style, different product** — grade **1** |

Graded labels matter here: "right style, wrong SKU" is most of what a fashion
search actually returns, and binary labels cannot express it. Anything not in
either list is graded **0**, which makes every verified metric a **lower bound**
— the system may have returned a good match nobody labelled.

To make the benchmark meaningful, grow this set to 40+ queries covering kurta
sets, sarees, jeans, footwear, menswear, and edge cases (multi-person photos,
occlusion, low light).

**Report the real-photo subset separately.** Clean product photos are the easy
case; mirror selfies and street photos with backgrounds are the honest one. The
gap between them is the real distance to Lens parity.

## Evaluation algorithm — two tiers, never mixed

For each query, the full `RetrievalWorker` pipeline runs (real scraping of
Amazon/Myntra/Flipkart/Ajio/Meesho/Savana → category gate → FashionCLIP visual
re-ranking of the whole pool → VLM verification of the top few). The worker's
complete ranked candidate list is kept, then metrics are computed in **two
tiers**.

The runner uses the **production** confidence threshold (`0.90`, matching
`api/search.py`, `planner.py` and `worker.py`). It previously ran at `0.85`;
because the threshold governs early-stopping, that benchmarked a *shorter*
search than the shipped product.

### Tier 1 — Verified (the only accuracy; requires human labels)

Standard graded IR metrics over the ranked list, on the **labelled subset only**:

| Metric | Meaning |
|---|---|
| `pool_hit` / `pool_recall` | Did the labelled product reach the candidate pool **at all**? Measures the scrapers + query ladder. |
| `hit@1/5/10` | Was *any* relevant product in the top k. (What the old `top1`/`top3` measured.) |
| `recall@1/5/10` | What **fraction of the known relevant set** made the top k. |
| `precision@1/5/10` | Fraction of the top k that is relevant. Denominator is k. |
| `mrr` | Mean reciprocal rank of the first relevant hit. |
| `ndcg@5` | Graded ranking quality, using the 2/1/0 grades. |
| `ranking_conversion` | `hit@1 ÷ pool_hit` — how much of what retrieval found, ranking actually surfaces. |
| `ece` | Expected calibration error over 10 bins: is a claimed 90% match right 90% of the time? |

**`pool_hit` vs `ranking_conversion` is the point of this tier.** One accuracy
number cannot tell you whether the scrapers never found the product or the
ranker buried it — and those need opposite fixes. If `pool_hit` is low, ranking
work is wasted; fix retrieval. If `pool_hit` is high but `ranking_conversion` is
low, the ranker is the bottleneck.

`ece` uses **10 bins**, not the old single-bin `|mean confidence − accuracy|`,
which cannot detect over-confidence on hard queries cancelling out
under-confidence on easy ones — precisely the failure calibration exists to catch.

Verified metrics are `null` until at least one query is labelled, and the
headline **never falls back to Tier 2**.

### Tier 2 — Self-graded proxy (diagnostic only, never the headline)

A product "counts" if its own colour sub-score ≥ 0.8 **and** its own FARS ≥ 0.55.
This is the system grading its own output. It measures internal consistency,
**not** correctness. Stored as `self_graded_proxy` with an inline warning.

Two things were wrong with the previous version of this metric and are fixed:

- It also required `category_matches(...)`, which **could never fail** —
  `worker.apply_gates` filters the pool with the identical call before anything
  is scored. The condition implied a check that wasn't happening.
- Its colour bar was `0.7`, the same constant `worker._select_color_aware` re-sorts
  the ranking to clear — so the metric was scoring the ranker against the very
  threshold it optimises toward. Raising it to `0.8` does not make it accuracy
  (nothing can), but it stops it being a tautology.

Also reported: **latency p50 / p95 / mean** (the early-stop makes the
distribution bimodal, so a mean alone is misleading), **`pipeline_completion_rate`**
(renamed from `success_rate`, which read as accuracy but only meant "returned
something without crashing"), **mean confidence**, and **`query_mix`** —
how many queries actually supplied a reference image versus ran text-only.

## Stage latency — `metrics.stage_latency`

A single `elapsed` number can say "p95 is 170s" and nothing about which stage to
fix, so every pipeline stage is timed independently (`app/core/timing.py`):
`decompose`, `segment`, `crop`, `scrape`, `index`, `gate`, `image_fetch`,
`embed`, `verify`, `score`, `explain`.

**Read these as occupancy, not additive cost.** The pipeline is concurrent —
marketplaces fan out together and garments are searched in parallel — so
`scrape` means "wall-clock during which at least one scrape was in flight", and
two stages can be in flight at once. `attributed_s` and `wall_clock_s` are both
reported, and their ratio (`coverage`) is published rather than implied:

- above 1.0 measures concurrency (real, expected)
- well below 1.0 means real time is being spent with no span around it, which is
  the signal to add one

Concurrent or nested entries of the *same* stage are not double-counted; they
contribute the union of their intervals once. `calls` still counts every entry,
so for `verify` it is a true count of provider requests.

Each stage reports `total_s` and `share` (summed across the pass — what to
optimise) alongside `p50_s`/`p95_s` (per-query spread — a stage with a low mean
and a high p95 is a tail problem, e.g. one bot-walled scrape, and wants a
different fix). Queries that crashed contribute no stage data and are excluded
from the denominator rather than padded with zeros.

A measured example (one two-garment image search, quota exhausted so every
verification 429'd):

```
scrape        22.63s  36.4%    6 calls   36 items
verify        15.32s  24.7%    6 calls   45 items   <- returned nothing
image_fetch   12.07s  19.4%    6 calls  387 items
embed          9.20s  14.8%    6 calls  387 items
decompose      3.64s   5.9%    1 call
explain        3.53s   5.7%    2 calls
score          2.69s   4.3%    6 calls  387 items
gate           0.02s   0.0%   12 calls  726 items
```

The point of the instrument, in one line: a quarter of that search was spent
waiting on API calls that could not succeed, and nothing in the previous
reporting could have shown it.

That measurement is what the circuit breaker (`app/core/vlm_breaker.py`) was
built from. With the breaker open, the same search reports:

```
scrape         96.20s  79.5%    4 calls   24 items
image_fetch    11.80s   9.8%    2 calls  170 items
embed           8.80s   7.3%    2 calls  170 items
...
verify          ABSENT — 0 API calls, 14 candidates skipped
```

`verify` disappears entirely rather than costing 15s to fail. The two runs are
not a controlled comparison — `scrape` was 22.6s in one and 96.2s in the other,
because DuckDuckGo-routed scrapers were failing during the second — and that
variance is itself the next thing to fix. What is directly attributable is the
verification stage going from 15.3s and 6 futile requests to zero of both.

## Circuit breaker — `metrics.verify_cost.breaker`

A quota failure (HTTP 429, or a message naming an exhausted quota) opens the
breaker for a cooldown; every VLM call site then goes straight to its local
fallback instead of paying seconds to be refused. Verification falls back to raw
embedding cosines, decomposition to the local FASHN parser, explanation to the
deterministic summary, and the agent to the query ladder — so a rate-limited
provider costs precision, never results.

Two properties matter more than the latency saving:

- **A timeout, a 500, a 503 "high demand", a DNS error and a bad response do NOT
  trip it.** Those are transient and say nothing about budget. Tripping on them
  would trade a network blip for a wholesale, invisible quality regression.
- **It closes again.** The cooldown honours the provider's `retryDelay` hint as a
  floor but never as a ceiling — Google returns ~22s next to a quota id reading
  `...PerDayPerProject...`, and a per-day budget does not refill in 22 seconds —
  and consecutive trips escalate geometrically to a hard cap so a long-running
  process always retries eventually. One probe request is admitted per expiry,
  not one per concurrent worker.

**This block must be read before quoting any relevance number.** `skipped_breaker`
counts candidates that never reached the verifier, and it is reported separately
from `cache_hits` for exactly that reason: without the distinction, a
quota-limited pass looks like a cheaply-cached one, and its metrics would
silently describe the embedding-only ranker rather than the full cascade. The run
summary prints an explicit warning when this happens.

## Verification cost — `metrics.verify_cost`

`api_calls` is the unit that maps to quota and money; `api_calls_per_query`
normalises it. Verdicts are cached durably by a hash of the entire model input
(`app/tools/vision/verdict_cache.py`), so `cache_hit_rate` is the number that
decides whether a large evaluation sweep is affordable at all. `cache_enabled`
is surfaced too — a run with the cache off otherwise looks like a cost
regression against a cached one.

## Retrieval policy A/B — ladder vs agent

Two policies decide WHAT to search. Both drive the identical `run_round()`
primitive (gather → gates → dedupe → embed-and-rank → VLM-verify → FARS), so any
metric difference is attributable to query selection and nothing else.

| | `ladder` (baseline) | `agent` |
|---|---|---|
| Decides queries | `build_query_variants()`, statically, before the search starts | the model, per step, from the previous round's outcome |
| Sees why a round failed | no | yes — gate drop counts, the best match's per-attribute sub-scores, and the titles the marketplaces returned |
| Can target specific marketplaces | no (always all six) | yes |
| Can trigger reverse-image search on demand | only automatically, on round 1 | yes, when it judges text search is the bottleneck |
| Retrieval budget | up to 7 rounds (widest case) | **6 searches**, 8 model steps |
| Reproducible | fully | no — one LLM call per step (temperature 0, but not bit-exact) |
| LLM calls for search decisions | 0 | 1 per step |

The agent is given a **smaller** retrieval budget than the ladder on purpose. If
it wins, it cannot have won by simply searching more.

### Running it

```bash
cd backend
FSA_BENCHMARK_AB=strategy ../venv/bin/python -c "import sys; sys.path.insert(0,'.'); sys.path.insert(0,'..'); \
from benchmark.benchmark_runner import run_evaluation_suite_sync; run_evaluation_suite_sync()"
```

Writes an `ab_strategy` block with both metric sets, the lift on verified
`hit@1`, and `agent_fell_back_on` (how many queries the agent could not handle
and the ladder took over). Every per-query row records its `strategy`,
`retrieval_rounds` and full `agent_trace`, so the actions chosen are inspectable
rather than a black box.

**Lift is `null` without ground-truth labels**, as everywhere else — differencing
two self-graded scores is not a measurement.

### Cost, and why this is not free to evaluate

The agent spends one LLM call per step *on top of* the existing verification and
explanation calls. A 10-query A/B is roughly:

```
10 queries x 2 passes x (~2-4 agent steps + 1 verify + 1 explanation)  ≈  80-120 calls
```

The Gemini free tier allows **20 requests per day**. The A/B is not runnable on it
— it 429s partway through and the affected queries fall back to the ladder, which
silently turns the comparison into ladder-vs-ladder. `agent_fell_back_on` exists
so that failure is visible in the output instead of quietly flattening the lift to
zero. Use a paid key before quoting any agent number.

## Reproducible runs: replay + 25-query A/B

`FSA_BENCHMARK_SPLITS` picks the query sets: `catalog` (default, Q1–Q10),
`realworld` (Q11–Q25, `extended/test_queries_realworld.json`) or `all`. Each row
carries its `split`; `metrics_by_split` and `ab_strategy.by_split` report them
separately. The A/B also writes `ab_strategy.per_query` and `paired_summary`:
per-query agent/ladder wins, losses and ties on hit@1 and MRR, with an exact
two-sided sign test. On the Mac, run **every** command below from the repo root
(`FSA_REPLAY_DIR` is a relative path):

```bash
export VLM_API_KEY=<key> VLM_BASE_URL=https://openrouter.ai/api/v1 VLM_MODEL=google/gemini-2.5-flash
export FSA_VLM_VERIFY_CHUNK=1 FSA_BENCHMARK_SPLITS=all FSA_REPLAY_DIR=data/replay_2026-11
# 1) record live scrapes into the frozen pool
FSA_REPLAY=record FSA_BENCHMARK_AB=strategy FSA_BENCHMARK_OUT=benchmark/results_record.json \
  PYTHONPATH=backend ./venv/bin/python -m benchmark.benchmark_runner
# 2) label the frozen pools (repeat with --strategy agent, and with
#    --queries benchmark/extended/test_queries_realworld.json), then --apply
#    with the same --queries the page was built from
FSA_REPLAY=replay ./venv/bin/python backend/scripts/label_ui.py --strategy ladder
./venv/bin/python backend/scripts/label_ui.py --apply labels.json
# 3) replay benchmark — run twice; per_query hit@1 must match between runs
FSA_REPLAY=replay PYTHONPATH=backend ./venv/bin/python -m benchmark.benchmark_runner
# 4) replay A/B
FSA_REPLAY=replay FSA_BENCHMARK_AB=strategy FSA_BENCHMARK_OUT=benchmark/results_ab.json \
  PYTHONPATH=backend ./venv/bin/python -m benchmark.benchmark_runner
```

- The record run's own numbers are not the measurement; the replay runs are.
- `replay_misses > 0` → rerun step 1 (record only fills the misses). One miss is
  one (marketplace, query) pair, so a whole unrecorded round adds ~6. Record
  mode re-scrapes stored empty results, so re-running it also retries sites
  that were rate-limited.
- `unjudged_top1 > 0` → label again; an unjudged top-1 scores as a miss. It
  only appears in A/B output (`ab_strategy.paired_summary`); a plain replay run
  shows `top1_judged` on each `per_query` row.
- `verify_cost.skipped_breaker` must be 0, or the pass ran a degraded ranker.
- Keep `data/catalog_index` unchanged across runs (or `FSA_DISABLE_INDEX=1` everywhere).
- `provenance.replay`, `provenance.verify_chunk` and `provenance.splits` record
  the setup; compare runs only when they match.
- Agent decision traces: one file per garment under `data/traces/`
  (each row's `trace_file`; `FSA_TRACE=0` disables).
- `extended/test_queries_realworld.json` is in the provenance fingerprint, so
  relabelling real-photo queries marks older results stale. That is expected.
- Quote the sign-test p with the result: n=25 is small, and a mean difference
  without it is easy to over-read.

## Provenance and staleness

Every run stamps a `provenance` block: the `code_fingerprint` (a hash of the
ranking / retrieval / calibration sources), git commit and dirty flag, the
embedding model that **actually** loaded, whether the fitted visual calibration
was applied or silently rejected, and the confidence threshold used.

`GET /api/benchmark/results` recomputes the fingerprint on every request and
marks the report `stale` when it no longer matches. This closes a real hole: the
committed results were produced on 2026-07-09, while `fars.py`, `worker.py` and
`embedding_ranker.py` were all rewritten on 2026-07-17 — so published numbers
described a pipeline that no longer existed, and the API served them as
`"status": "success"`. Results with no provenance block are marked
`unverifiable`.

## Labelling (how to make Tier 1 real)

`backend/scripts/label_ui.py` generates a shuffled, score-blind grading page for this.

1. Run a query, or search the query image on the marketplaces yourself.
2. Find the listing(s) that are the **exact** garment → `known_product_urls`.
3. Find listings that are the **same style, different product** →
   `related_product_urls`.
4. Re-run — those queries now contribute to verified accuracy.

Aim for 40+ labelled queries spanning kurta sets, sarees, jeans, footwear,
menswear and edge cases (multi-person, occlusion, low light). Where practical
have a second person label blind and record the disagreement rate; a metric
whose labels nobody can reproduce is not much better than a self-graded one.

## Ablations — the numbers worth reporting

Accuracy alone does not show *your* contribution. On a labelled set, measure
`hit@1` / `mrr` for each configuration and report the deltas:

| Configuration | Isolates |
|---|---|
| Text-only (no visual re-rank) | Whether visual re-ranking earns its complexity |
| + CLIP re-rank, no VLM verify | The embedding model's standalone contribution |
| + VLM verification of top-k | Whether the paid call is worth it |
| Round 1 only vs full query ladder | Whether progressive broadening recovers products |
| Colour-broadening on / off | The `_base_color()` recall fix, as a number |
| FashionCLIP vs Marqo-FashionSigLIP | The "+57%" claim, on **this** data |
| Catalog index off / on | Already automated — see the A/B section below |

## Comparing against Google Lens / marketplace image search (manual protocol)

These systems have no scriptable API, so the comparison must be run by hand —
anything else is fiction:

1. Use the **exact same query images** from `test_queries.json`.
2. For each image, upload it to Google Lens (or Myntra/Flipkart camera search).
3. Record whether the **first shopping result** is a relevant match (same
   category + color + style, purchasable in India) → baseline Top-1.
4. Record whether **any of the first three** shopping results is relevant →
   baseline Top-3.
5. Time from upload to results rendered → baseline search time.
6. Have a second person repeat the judgment blind; disagreements resolved by a
   third. Enter the measured numbers into `benchmark/baselines.json` under the
   baseline's name (see the `_example` entry there for the expected fields).
   The runner merges that file into `results.json` on every run — never edit
   `results.json` by hand; it is overwritten.

## Running

```bash
cd backend
../venv/bin/python -c "import sys; sys.path.insert(0,'.'); sys.path.insert(0,'..'); \
from benchmark.benchmark_runner import run_evaluation_suite_sync; run_evaluation_suite_sync()"
```

or POST `/api/benchmark/run` from the UI. Results land in `benchmark/results.json`
including per-query details (retrieved product, marketplace, FARS, latency,
stage breakdown, verification cost).

### Environment knobs

| Variable | Default | Effect |
|---|---|---|
| `FSA_VERDICT_CACHE` | on | `0`/`false`/`off`/`no` disables verdict caching entirely |
| `FSA_VERDICT_CACHE_PATH` | `data/verdict_cache.jsonl` | Where verdicts are appended |
| `FSA_VLM_VERIFY_CHUNK` | `0` | Products per verification request. `0` = one batched request for all top-K (production). `1` = one product per request |

**Why `FSA_VLM_VERIFY_CHUNK=1` exists.** Verification is batched, and the prompt
asks for relative judgements across the group, so a product's score depends on
which others it was scored alongside. A cached verdict is therefore only valid
for the exact group that produced it — which is why the key covers the whole
model input and lookups are all-or-nothing per group. With `chunk=1` each key
covers exactly one product, so every verdict becomes individually reusable:

```bash
FSA_VLM_VERIFY_CHUNK=1 ...   # K requests instead of 1, but each verdict is permanent
```

That is the mode for a **verify-top-K sweep** — score a fixed candidate pool
exhaustively, then measure what fraction of the expensive verifier's top-5 the
cheap embedding stage retains at each K. The smallest K where retention plateaus
is the value that belongs in `VLM_VERIFY_TOP_K`, and the ratio of that K to the
pool size is the cascade's cost saving. Under a 20-request/day free tier the
sweep is only possible because the cache turns the quota into a budget that
accumulates across days and makes re-runs free.

**What the cache does not do:** against live marketplaces a re-run scrapes
different listings, so the group differs, the key differs, and the verdicts are
correctly recomputed. The cache pays off over a *frozen* pool, which is exactly
what a sweep uses. It is not a way to make an end-to-end benchmark re-run free.

## A/B: does our own visual index actually help?

If a visual catalog index has been built (`data/catalog_index/`), the runner
automatically executes **two passes** — index **OFF** then index **ON** — and
writes an `ab_index` block with both metric sets plus the **lift** on verified
`hit@1`. This measures the index's contribution instead of assuming it. With no
index built, it runs a single pass.

**Lift is reported only when both passes have ground-truth labels**
(`lift_available`). Differencing two self-graded scores is not a measurement, so
without labels the lift stays `null` rather than producing a plausible number.

## Keeping the index fresh / growing

The index is a *seeded* crawl, so recall grows as you add to it:

```bash
# incremental refresh — keeps existing products, adds only new ones
./venv/bin/python backend/scripts/build_index.py --append
# add breadth
./venv/bin/python backend/scripts/build_index.py --append --marketplaces myntra,amazon,flipkart --queries-file my_queries.txt
```

Or trigger a refresh from the running app: `POST /api/index/refresh` (poll
`GET /api/index/status`). For a server, cron the `--append` command on a
schedule (e.g. every 6 hours).

## Refinement chat accuracy

30 scripted refine-chat requests (`benchmark/refinement_cases.json`) against one
fixed set of results, each graded on the **constraint state it produces** —
memory, action type, which pieces a rerun re-searches with which fields (or which
ranks a filter keeps) — never by an LLM judge. Target: **≥ 80%**.

```bash
PYTHONPATH=backend ./venv/bin/python -m benchmark.refinement_eval            # LLM (needs VLM_API_KEY)
PYTHONPATH=backend ./venv/bin/python -m benchmark.refinement_eval --rules    # rule-fallback baseline
PYTHONPATH=backend ./venv/bin/python -m benchmark.refinement_eval --delay 12 # 15-RPM free tier
```

**Reading it.** One `PASS`/`FAIL` line per case (`[llm]`/`[rules]` = who answered;
failures as `key: want X, got Y`), then total, by-source and by-tag counts, saved to
`refinement_results[_rules].json` with fingerprint, commit and `llm_fallbacks`.
Quote the ≥ 80% only from a run with `llm_fallbacks: 0` (else a WARNING prints).

**Caveats.** One fixture (a kurta + a dupatta). The 30 cases and their
expectations are author-written. The rules baseline scores 12/30 (40%), so the
set separates a keyword parser from real understanding. Temperature 0 is not
bit-exact across provider calls, so run twice and report both. Memory budgets are
global, so a per-piece budget ("a different dupatta under 800") is graded by the
rerun's piece plus the global budget. The two explain cases grade **no state
change + an on-topic reply** (a keyword list), not the quality of the explanation.

**Cost.** Most cases make 2–3 LLM calls (`MAX_STEPS` = 3), so ≤ 90 requests. At
15 requests/minute use `--delay 12` (≈ 6–7 min): a 429 opens the VLM breaker for
at least 60 s and the cases in that window fall back to rules (the WARNING says how
many).
