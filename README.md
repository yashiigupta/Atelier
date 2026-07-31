# Atelier — Multi-Agent Fashion Retrieval System

Upload a photo of an outfit; get back the closest purchasable products from six
Indian marketplaces, with confidence scores and explanations. Built as a
retrieval-first system: the interesting problems are candidate generation,
multimodal ranking, and honest measurement — not the chat UI.

**Stack:** FastAPI · Python · PyTorch (FashionCLIP, SegFormer) · Playwright ·
Gemini (any OpenAI-compatible VLM) · vanilla JS frontend.

## How a search works

1. **Decompose.** The uploaded image is scanned two ways: a SegFormer human
   parser (`fashn-ai/fashn-human-parser`) answers *where* each garment is
   (pixel masks → background-free crops), and a VLM answers *what* it is
   (category, colour, fabric, pattern…). Coordinated Indian sets
   (kurta + palazzo + dupatta) are merged into one item. If the VLM is
   unavailable, a local mask-only fallback keeps the pipeline alive. The user
   can correct or draw bounding boxes by hand.
2. **Spawn workers.** A planner turns each garment into an independent
   retrieval task and runs the workers in parallel under a wall-clock deadline,
   streaming progress to the browser over Server-Sent Events.
3. **Search.** Each worker walks a multi-stage query ladder (detailed → drop
   fabric/pattern → broaden colour family) across Amazon, Myntra, Flipkart,
   Ajio, Savana and Meesho concurrently. Scraping is adaptive: plain HTTP
   first, headless Playwright Chromium when a site walls it off, and a
   DuckDuckGo fallback route with og:image enrichment for JS-only storefronts.
   A FashionCLIP index of crawled products adds reverse-image recall on the
   first round. Pools reach 200–500 candidates per garment.
4. **Rank (FARS).** Every candidate photo is scored by FashionCLIP (cosine
   similarity calibrated to a probability via a fitted logistic); the top
   candidates get one batched VLM verification (cached durably, guarded by a
   quota circuit-breaker). FARS combines the signals — 35% visual, 20% colour,
   15% fabric, 10% pattern, 10% fit, 5% price, 5% availability — renormalised
   over what is actually assessable, behind hard category and gender gates.
5. **Explain.** Results carry per-component score breakdowns and honest
   explanations (an explanation may not claim a colour match the sub-scores
   don't support). Workers early-stop when confidence crosses the threshold.
   After results land, constraints can be refined conversationally
   ("same but under ₹1000", "in blue") and the search re-runs.

## Retrieval policies

The default policy is the deterministic query ladder above. A second,
LLM-driven policy exists (`backend/app/planner/agent.py`): a tool-calling agent
that sees each round's failure diagnostics (per-gate drop counts, returned
titles, best sub-scores) and chooses the next action itself — reformulate,
target one marketplace, or fire the visual index — under step and time budgets,
falling back to the ladder on any failure. The benchmark has an A/B hook to
compare the two (`FSA_BENCHMARK_AB=strategy`).

## Benchmark (honest by construction)

`benchmark/` holds a 10-query set with human-labelled graded ground truth
(exact = 2, close = 1), labelled through a shuffled, score-blind grading page
(`backend/scripts/label_ui.py`). Metrics are two-tier: **verified** numbers
(hit@k, recall, MRR, nDCG@5, multi-bin calibration error) are computed only
against human labels and are the only quotable tier; the system's self-graded
FARS proxy is reported as a consistency diagnostic and never used as a
headline. Results are stamped with a fingerprint of the scoring code, and the
API marks them stale if the code has changed since the run.

Verified results from the labelled evaluation run (2026-07-31, embedding-only
ranking; VLM verification was quota-blocked):

- **hit@1 70% · hit@5 90% · pool-hit 100%** — the relevant product was
  retrieved for every query; ranking, not retrieval, is the remaining gap.
- The FashionCLIP visual index is the largest single lever: the built-in A/B
  measured **top-1 40% (index off) → 70% (index on)**.

One methodological caveat, stated openly: the benchmark scrapes marketplaces
LIVE, so candidate pools shift between runs while the human labels stay
anchored to the pools they were graded on. Re-runs therefore read lower than
the labelled run (unlabelled-but-relevant results count as misses — the
committed `results.json` is one such re-run), and every verified number is a
lower bound. Making runs reproducible needs a frozen-pool replay mode; that is
the known next step for the eval harness.

`benchmark/extended/` holds a deliberately harder 15-query split of real
Pinterest/phone photos, with a manually measured Google Lens baseline for the
same images (Lens 80% top-1 vs 33% here — see `extended/README.md` for the
architectural reason and the honest caveats in both directions).

## Running it

```bash
python -m venv venv && venv/bin/pip install -r requirements.txt
venv/bin/playwright install chromium
cp backend/.env.example backend/.env   # add a VLM key (optional — degrades gracefully)
cd backend && ../venv/bin/uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000. Both local models (segmentation + FashionCLIP)
warm up at startup (~30 s cold). Tests: `cd backend && ../venv/bin/python -m
pytest app/tests` (593 tests, no network).

Benchmark: `POST /api/benchmark/run` from the Benchmarks tab, or:

```bash
cd backend && ../venv/bin/python -c "import sys; sys.path.insert(0,'..'); \
  from benchmark.benchmark_runner import run_evaluation_suite_sync; run_evaluation_suite_sync()"
```

Rebuild/refresh the visual index: `backend/scripts/build_index.py`.

## Layout

```
backend/app/
  api/            search (SSE), vision, benchmark, index endpoints
  planner/        planner (orchestration) · worker (retrieval loop) · agent (LLM policy)
  tools/vision/   VLM decomposition · SegFormer segmentation · verdict cache
  tools/search/   6 marketplace scrapers · adaptive fetch engine · visual index
  tools/ranking/  FARS · FashionCLIP ranker + fitted calibration
  core/           config · security · circuit breaker · timing · provenance
benchmark/        runner · queries · labels · results · extended real-photo split
frontend/         chat UI: upload → auto-detected boxes → SSE progress → results
```

## Known limitations

Latency is scraping-bound (p50 ≈ 1 min; the 10 s target needs index-first
retrieval). The CLIP calibration is fitted on a small pair set and is
provisional. Verified metrics treat unlabelled products as irrelevant, so they
are lower bounds. Marketplace scrapers break when sites change; Savana and
Meesho are thin (DuckDuckGo-routed). Real-world photos remain the open problem
— see the extended split.
