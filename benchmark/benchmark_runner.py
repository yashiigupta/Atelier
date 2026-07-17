"""
Honest benchmark runner for the Fashion Search Agent.

Methodology (see benchmark/BENCHMARK.md).

There are TWO tiers of number here and they are never mixed:

  TIER 1 — VERIFIED. Standard information-retrieval metrics computed against
  human-labelled ground truth (`known_product_urls` / `related_product_urls`).
  These are the only numbers that measure whether the system found the right
  product. They separate two failure modes that a single score cannot:

      pool_recall   did the correct product make it into the candidate pool at
                    all?  -> measures the scrapers + the query ladder.
      recall@k      given that it was in the pool, did ranking surface it?
      mrr / ndcg@5  how well was it ranked, with graded relevance.

  If pool_recall is low, ranking work is wasted effort — fix retrieval. If
  pool_recall is high but recall@1 is low, the ranker is the bottleneck.

  TIER 2 — SELF-GRADED PROXY. The system's own FARS score thresholded. This is
  a self-consistency diagnostic, NOT accuracy, and it is deliberately NOT
  promoted to the headline: `_headline()` returns None when there are no labels
  rather than silently substituting the proxy.

No numbers are floored, simulated or invented. Baseline systems (Google Lens,
Myntra/Flipkart image search) cannot be scripted against; they must be measured
manually with the same query set — the protocol is in BENCHMARK.md.

Every run stamps the code fingerprint that produced it (see
app/core/provenance.py) so a stale result can never again be served as current.
"""

import os
import json
import time
import math
import asyncio
import httpx
import io
from datetime import datetime
from typing import Optional
from PIL import Image
from app.schemas.fashion import ClothingItem, ProductMatch
from app.planner.worker import RetrievalWorker
from app.core.provenance import runtime_provenance
from app.core.timing import SpanRecorder, merge_snapshots
from app.core.vlm_breaker import get_vlm_breaker
from app.tools.vision.verdict_cache import get_verdict_cache

try:
    from app.planner.agent import MAX_STEPS as _AGENT_MAX_STEPS, MAX_SEARCH_CALLS as _AGENT_MAX_SEARCH_CALLS
except Exception:  # pragma: no cover - agent module optional
    _AGENT_MAX_STEPS = _AGENT_MAX_SEARCH_CALLS = None

TEST_QUERIES_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "test_queries.json")
)
RESULTS_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "results.json")
)
BASELINES_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "baselines.json")
)


def load_manual_baselines(path=None):
    """Hand-measured baseline numbers (Google Lens, marketplace image search).

    These systems have no scriptable API, so their numbers are measured by a
    human following the protocol in BENCHMARK.md and stored in
    benchmark/baselines.json — a file this runner never writes. Previously the
    report hardcoded `"baselines": {}` on every run, silently wiping anything
    a human had entered into results.json by hand.

    Returns {} when the file is absent. Raises on a malformed file rather than
    silently dropping measured data. Keys starting with "_" are ignored so the
    file can carry instructions for the person filling it in.
    """
    path = path or BASELINES_PATH
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object keyed by baseline name")
    baselines = {}
    for name, entry in data.items():
        if name.startswith("_"):
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"baseline {name!r} in {path} must be an object")
        baselines[name] = {**entry, "source": "manual measurement (benchmark/baselines.json)"}
    return baselines

# Production defaults, mirrored here on purpose. The benchmark previously ran at
# 0.85 while app/api/search.py, planner.py and worker.py all default to 0.90 —
# and since the threshold governs early-stopping, the benchmark was exercising a
# SHORTER search than the shipped product. Benchmarking a configuration nobody
# ships makes the numbers unquotable, so this now tracks production.
PRODUCTION_CONFIDENCE_THRESHOLD = 0.90

# Graded relevance. Binary labels cannot express "right style, wrong SKU", which
# is most of what a fashion search actually returns — and it is the distinction
# the visual calibration data already shows is genuinely hard.
GRADE_EXACT = 2      # known_product_urls: the same product
GRADE_RELATED = 1    # related_product_urls: same style, different product

# Ranking cutoffs reported.
K_VALUES = (1, 5, 10)
NDCG_K = 5
# Bins for expected-calibration-error. The old single-bin |mean_conf - accuracy|
# could not detect over-confidence on hard queries cancelling out
# under-confidence on easy ones — the exact failure calibration exists to catch.
ECE_BINS = 10


# --------------------------------------------------------------------------- #
# Ground truth
# --------------------------------------------------------------------------- #

# Path segments that are tracking noise, not product identity. Amazon appends
# `/ref=sr_1_19` where the number is the SEARCH POSITION, so the same product
# returned at a different rank has a different URL. Stripping only `?query`
# params was not enough: a label saved at one position would fail to match the
# same product at another, scoring a correct hit as a miss — and duplicates of
# one product would each count separately toward precision@k.
_TRACKING_SEGMENTS = ("/ref=", "/ref/")


def _norm_url(u: str) -> str:
    """Stable product identity from a marketplace URL.

    Marketplace URLs carry session/tracking query strings (Flipkart's `ssid=`,
    `srno=`, `otracker=`) and tracking PATH segments (Amazon's `/ref=sr_1_N`),
    both of which differ between fetches of the same product."""
    u = (u or "").split("?")[0]
    for seg in _TRACKING_SEGMENTS:
        idx = u.find(seg)
        if idx != -1:
            u = u[:idx]
    return u.rstrip("/")


def build_label_map(q: dict) -> dict:
    """{normalized_url: grade} from a test query's human labels."""
    labels = {}
    for u in (q.get("related_product_urls") or []):
        if u:
            labels[_norm_url(u)] = GRADE_RELATED
    # Exact wins if a URL somehow appears in both lists.
    for u in (q.get("known_product_urls") or []):
        if u:
            labels[_norm_url(u)] = GRADE_EXACT
    return labels


def grade_of(match: ProductMatch, labels: dict) -> int:
    """Human-assigned relevance grade for a retrieved product (0 if unlabelled).

    NOTE: an unlabelled product scores 0, which makes every metric here a LOWER
    BOUND on true performance — the system may have returned an excellent match
    the labeller never saw. That bias is the honest direction to err in, but it
    means these numbers should be read alongside `labelled_total`."""
    return labels.get(_norm_url(match.product.url), 0)


# --------------------------------------------------------------------------- #
# Information-retrieval metrics (graded, computed against human labels only)
# --------------------------------------------------------------------------- #

def hit_at_k(grades: list, k: int) -> float:
    """1.0 if ANY relevant product appears in the top k. (Also called
    success@k. This is what the old `top1`/`top3` numbers were measuring.)"""
    return 1.0 if any(g > 0 for g in grades[:k]) else 0.0


def recall_at_k(grades: list, n_relevant: int, k: int) -> float:
    """Proper recall: what FRACTION of the known relevant set made the top k."""
    if n_relevant <= 0:
        return 0.0
    return sum(1 for g in grades[:k] if g > 0) / n_relevant


def precision_at_k(grades: list, k: int) -> float:
    """Fraction of the top k that is relevant. Denominator is k, not
    len(grades[:k]) — returning 3 results and getting 1 right is P@5 = 0.2, not
    0.33. The old implementation divided by the short list and overstated."""
    if k <= 0:
        return 0.0
    return sum(1 for g in grades[:k] if g > 0) / k


def reciprocal_rank(grades: list) -> float:
    """1/rank of the first relevant product, 0 if none was retrieved."""
    for i, g in enumerate(grades, start=1):
        if g > 0:
            return 1.0 / i
    return 0.0


def _dcg(grades: list, k: int) -> float:
    return sum((2 ** g - 1) / math.log2(i + 1)
               for i, g in enumerate(grades[:k], start=1))


def ndcg_at_k(grades: list, all_grades: list, k: int) -> float:
    """Graded ranking quality, normalized by the best achievable ordering of the
    labels that exist for this query."""
    ideal = sorted(all_grades, reverse=True)
    idcg = _dcg(ideal, k)
    if idcg <= 0:
        return 0.0
    return _dcg(grades, k) / idcg


def expected_calibration_error(pairs: list, bins: int = ECE_BINS) -> float:
    """Multi-bin ECE over (confidence, was_correct) pairs.

    sum over bins of (|bin|/N) * |mean_confidence_in_bin - accuracy_in_bin|."""
    if not pairs:
        return 0.0
    n = len(pairs)
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        # Last bin is closed on the right so confidence == 1.0 is counted.
        in_bin = [(c, a) for c, a in pairs
                  if (lo <= c < hi) or (b == bins - 1 and c == hi)]
        if not in_bin:
            continue
        mean_conf = sum(c for c, _ in in_bin) / len(in_bin)
        acc = sum(a for _, a in in_bin) / len(in_bin)
        total += (len(in_bin) / n) * abs(mean_conf - acc)
    return total


# --------------------------------------------------------------------------- #
# Tier 2: self-graded proxy (diagnostic only)
# --------------------------------------------------------------------------- #

# Deliberately NOT 0.7. worker._select_color_aware re-sorts the ranking to
# promote candidates over a 0.7 colour sub-score, so a proxy gated at 0.7 was
# scoring the ranker against the very constant it optimizes toward. Raising the
# bar does not make the proxy an accuracy metric — nothing can, it is computed
# from the system's own output — but it stops it from being a tautology.
PROXY_COLOR_MIN = 0.8
PROXY_FARS_MIN = 0.55


def proxy_relevant(query: ClothingItem, match: ProductMatch) -> bool:
    """SELF-GRADED consistency check: did the pipeline's own scores clear a bar?

    This is not accuracy and must never be quoted as such — the system is
    grading its own homework. Kept only as a smoke signal for "did scoring
    collapse", and reported under `self_graded_proxy` with a health warning.

    A category-gate check used to live here. It was dead code: worker.apply_gates
    filters the pool with the identical `category_matches` call before anything
    is scored, so every candidate reaching this function has already passed and
    the condition could never return False. Removed rather than left to imply a
    check that wasn't happening."""
    if match.sub_scores.color < PROXY_COLOR_MIN:
        return False
    return match.fars_score >= PROXY_FARS_MIN


# --------------------------------------------------------------------------- #
# Per-query evaluation
# --------------------------------------------------------------------------- #

async def _load_query_crop(q: dict) -> Optional[bytes]:
    """Fetch the reference photo and produce the same crop the live planner
    would. Returns None when there is no image or it can't be processed."""
    if not q.get("query_image_url"):
        return None
    try:
        image_ref = q["query_image_url"]
        if image_ref.startswith(("http://", "https://")):
            from app.tools.search import fetch_engine
            async with httpx.AsyncClient(headers=fetch_engine.image_headers(),
                                         timeout=10, follow_redirects=True) as client:
                response = await client.get(image_ref)
                if response.status_code != 200:
                    print(f"Benchmark: query image for {q['query_id']} -> HTTP {response.status_code}")
                    return None
                image_bytes = response.content
        else:
            # Local file, relative paths resolved against benchmark/ so real
            # test photos can live in benchmark/test_images/.
            path = image_ref if os.path.isabs(image_ref) else \
                os.path.join(os.path.dirname(__file__), image_ref)
            with open(path, "rb") as fh:
                image_bytes = fh.read()

        # Preferred: garment-masked crop via FASHN segmentation (same path
        # the live planner uses).
        from app.tools.vision.segmentation import OutfitSegmentation
        try:
            seg = OutfitSegmentation(image_bytes)
            if await seg.parse():
                crop = seg.crop_for_category(q["category"], q.get("bounding_box"))
                if crop:
                    print(f"Benchmark: segmentation crop used for query {q['query_id']}")
                    return crop
        except Exception as e:
            print(f"Benchmark: segmentation failed for query {q['query_id']}: {e}")

        # Fallback: plain bounding-box crop.
        pil_img = Image.open(io.BytesIO(image_bytes))
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
        if q.get("bounding_box"):
            ymin, xmin, ymax, xmax = q["bounding_box"]
            w, h = pil_img.size
            pil_img = pil_img.crop((xmin * w, ymin * h, xmax * w, ymax * h))
        buffered = io.BytesIO()
        pil_img.save(buffered, format="JPEG", quality=85)
        print(f"Benchmark: bbox crop used for query {q['query_id']}")
        return buffered.getvalue()
    except Exception as e:
        print(f"Benchmark: failed to fetch query image for query {q['query_id']}: {e}")
        return None


async def evaluate_query(q: dict, strategy: str = "ladder"):
    item = ClothingItem(
        id=q["query_id"],
        category=q["category"],
        color=q["color"],
        fabric=q.get("fabric"),
        pattern=q.get("pattern"),
        fit=q.get("fit"),
        sleeve=q.get("sleeve"),
        neckline=q.get("neckline"),
        length=q.get("length"),
        gender=q.get("gender", "Women"),
        confidence=1.0
    )

    crop_bytes = await _load_query_crop(q)
    # Whether the query actually exercised the VISUAL path. Six of the ten
    # original queries had query_image_url: null, so they were pure text
    # retrieval being reported under a visual-search benchmark. Recorded per
    # query and aggregated so the two are never conflated again.
    visual_query = crop_bytes is not None

    # target_price was declared on every test query and never passed to the
    # worker, so the 5% price component was pinned at 1.0 for every candidate in
    # every run. Passed as a SOFT target (no min/max) so it scores without
    # hard-filtering the pool.
    price_constraint = None
    if q.get("target_price"):
        price_constraint = {
            "min": None, "max": None, "exclusive_max": False,
            "target": float(q["target_price"]),
        }

    threshold = q.get("confidence_threshold", PRODUCTION_CONFIDENCE_THRESHOLD)
    # One recorder per query: the benchmark runs queries sequentially, so a
    # per-query snapshot is the unit that can be aggregated into percentiles.
    spans = SpanRecorder()
    worker = RetrievalWorker(
        item_id=q["query_id"],
        query_item=item,
        crop_bytes=crop_bytes,
        confidence_threshold=threshold,
        price_constraint=price_constraint,
        search_strategy=strategy,
        spans=spans,
    )

    start_time = time.time()
    best = await worker.execute()
    elapsed = time.time() - start_time

    ranked = worker.ranked_matches  # already sorted by FARS desc

    labels = build_label_map(q)
    has_labels = bool(labels)
    n_relevant = len(labels)

    # Grades of the ranked list, and of the whole scored pool.
    grades = [grade_of(m, labels) for m in ranked]

    row = {
        "query_id": q["query_id"],
        "elapsed": round(elapsed, 2),
        "visual_query": visual_query,
        "pool_size": len(ranked),
        # Which policy ran, and what it actually did. A ladder-vs-agent lift is
        # only interpretable alongside the actions the agent chose and how much
        # retrieval budget it spent.
        "strategy": getattr(worker, "strategy", strategy),
        "retrieval_rounds": (len([t for t in getattr(worker, "agent_trace", [])
                                  if t.get("action", "").startswith("search")])
                             or None),
        "agent_trace": getattr(worker, "agent_trace", None) or None,
        # Where this query's wall-clock went, and what the expensive stage cost.
        # `elapsed` alone said "p95 is 170s" and nothing about which stage to fix.
        "stages": spans.snapshot(),
        "verify_cost": {
            "api_calls": worker.verify_api_calls,
            "cache_hits": worker.verify_cache_hits,
            "cache_misses": worker.verify_cache_misses,
            "skipped_breaker": worker.verify_skipped_breaker,
        },
        "has_labels": has_labels,
        "labelled_total": n_relevant,
        # Tier 2 — self-graded, diagnostic only.
        "proxy": {
            f"hit@{k}": hit_at_k([1 if proxy_relevant(item, m) else 0 for m in ranked], k)
            for k in K_VALUES
        },
        # Tier 1 — populated only when human labels exist.
        "verified": None,
        # `confidence` and `best_product` must describe the SAME product.
        # worker.execute() can return a colour-aware pick that differs from
        # ranked[0], and the old code took confidence from ranked[0] while
        # reporting best from execute() — so a published confidence could belong
        # to a different listing than the published result.
        "confidence": round(best.fars_score, 3) if best else 0.0,
        "pipeline_completed": 1.0 if best else 0.0,
        "best_product": (
            {
                "title": best.product.title,
                "marketplace": best.product.marketplace,
                "url": best.product.url,
                "fars": best.fars_score,
                "grade": grade_of(best, labels) if has_labels else None,
            } if best else None
        ),
    }

    if has_labels:
        row["verified"] = {
            **{f"hit@{k}": hit_at_k(grades, k) for k in K_VALUES},
            **{f"recall@{k}": round(recall_at_k(grades, n_relevant, k), 3) for k in K_VALUES},
            **{f"precision@{k}": round(precision_at_k(grades, k), 3) for k in K_VALUES},
            "mrr": round(reciprocal_rank(grades), 3),
            f"ndcg@{NDCG_K}": round(ndcg_at_k(grades, list(labels.values()), NDCG_K), 3),
            # Retrieval vs ranking: was the right product ANYWHERE in the pool?
            "pool_recall": round(recall_at_k(grades, n_relevant, len(grades) or 1), 3),
            "pool_hit": 1.0 if any(g > 0 for g in grades) else 0.0,
        }

    return row


def _error_row(q: dict, err: str) -> dict:
    """A crashed query still counts against us.

    The old error row set has_labels=False even for a labelled query, which
    quietly removed it from the verified denominator while still counting as a
    zero in the proxy denominator — so a crash could only ever hurt the
    diagnostic and never the headline. Labels are a property of the QUERY, not
    of whether the run succeeded, so they are preserved and the query scores 0."""
    labels = build_label_map(q)
    has_labels = bool(labels)
    zeros = {
        **{f"hit@{k}": 0.0 for k in K_VALUES},
        **{f"recall@{k}": 0.0 for k in K_VALUES},
        **{f"precision@{k}": 0.0 for k in K_VALUES},
        "mrr": 0.0, f"ndcg@{NDCG_K}": 0.0, "pool_recall": 0.0, "pool_hit": 0.0,
    }
    return {
        "query_id": q["query_id"], "elapsed": 0.0,
        "visual_query": bool(q.get("query_image_url")),
        "pool_size": 0, "strategy": None, "retrieval_rounds": None, "agent_trace": None,
        "stages": None,
        "verify_cost": {"api_calls": 0, "cache_hits": 0, "cache_misses": 0,
                         "skipped_breaker": 0},
        "has_labels": has_labels, "labelled_total": len(labels),
        "proxy": {f"hit@{k}": 0.0 for k in K_VALUES},
        "verified": zeros if has_labels else None,
        "confidence": 0.0, "pipeline_completed": 0.0,
        "best_product": None, "error": err,
    }


async def run_pass(queries: list, strategy: str = "ladder") -> list:
    """Runs every query once through the full pipeline, returning per-query rows."""
    per_query = []
    for q in queries:
        print(f"  [{strategy}] Query {q['query_id']}: {q['color']} {q['category']}...")
        try:
            res = await evaluate_query(q, strategy=strategy)
        except Exception as e:
            print(f"  Error evaluating query {q['query_id']}: {e}")
            res = _error_row(q, str(e))
        per_query.append(res)
    return per_query


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #

def _mean(vals: list) -> float:
    vals = [v for v in vals if v is not None]
    return (sum(vals) / len(vals)) if vals else 0.0


def _percentile(vals: list, p: float) -> float:
    """Nearest-rank percentile. Reported instead of relying on the mean alone:
    the confidence-threshold early-stop makes the latency distribution bimodal
    (stop at round 1 vs run all nine query variants), and a mean hides that."""
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(p / 100 * len(s)) - 1))
    return s[idx]


def _stage_breakdown(per_query: list) -> dict:
    """Per-stage latency, aggregated two ways because they answer two questions.

    `totals` (summed) answers "where did the wall-clock go across the pass?" —
    the number that tells you what to optimise. `p50`/`p95` answer "how variable
    is that stage?" — a stage with a low mean and a high p95 is a tail problem
    (one bot-walled scrape), not a throughput problem, and the two want
    different fixes.

    Only queries that produced a snapshot count; a crashed query has no stage
    data and padding it with zeros would flatter every percentile."""
    snapshots = [r.get("stages") for r in per_query if r.get("stages")]
    merged = merge_snapshots(snapshots)
    if not merged:
        return {"available": False,
                "note": "No stage data (all queries failed before instrumentation)."}

    names = list(merged["stages"].keys())
    per_stage = {}
    for name in names:
        vals = [s["stages"][name]["seconds"] for s in snapshots if name in s["stages"]]
        agg = merged["stages"][name]
        per_stage[name] = {
            "total_s": agg["seconds"],
            "share": agg["share"],
            "calls": agg["calls"],
            "items": agg["items"],
            "mean_s": round(_mean(vals), 2),
            "p50_s": round(_percentile(vals, 50), 2),
            "p95_s": round(_percentile(vals, 95), 2),
            "queries_touching": len(vals),
        }

    ranked = sorted(per_stage.items(), key=lambda kv: kv[1]["total_s"], reverse=True)
    return {
        "available": True,
        "queries_measured": merged["queries"],
        "wall_clock_s": merged["wall_clock_s"],
        "attributed_s": merged["attributed_s"],
        "coverage": merged["coverage"],
        "slowest_stage": ranked[0][0] if ranked else None,
        "stages": {name: per_stage[name] for name, _ in ranked},
        "note": merged["note"],
    }


def _verify_cost(per_query: list) -> dict:
    """Cost of the expensive cascade stage, in the unit that maps to quota."""
    calls = sum((r.get("verify_cost") or {}).get("api_calls", 0) for r in per_query)
    hits = sum((r.get("verify_cost") or {}).get("cache_hits", 0) for r in per_query)
    misses = sum((r.get("verify_cost") or {}).get("cache_misses", 0) for r in per_query)
    skipped = sum((r.get("verify_cost") or {}).get("skipped_breaker", 0) for r in per_query)
    served = hits + misses
    cache = get_verdict_cache()
    return {
        "api_calls": calls,
        # Candidates the circuit breaker declined to verify. Without this a
        # quota-limited pass reads as a cheap one, and any relevance number from
        # it would be quietly comparing a degraded ranker against a full one.
        "skipped_breaker": skipped,
        "breaker": get_vlm_breaker().state(),
        "api_calls_per_query": round(calls / (len(per_query) or 1), 2),
        "verdicts_served": served,
        "cache_hits": hits,
        "cache_misses": misses,
        # The number that decides whether an evaluation sweep is affordable.
        "cache_hit_rate": round(hits / served, 3) if served else None,
        "cache_enabled": cache.enabled,
        "cache_entries": cache.stats()["entries"],
    }


def aggregate(per_query: list) -> dict:
    """Builds the metrics block (verified + proxy + timing) from per-query rows."""
    n = len(per_query) or 1
    times = [r["elapsed"] for r in per_query]

    labelled = [r for r in per_query if r.get("has_labels")]
    n_labelled = len(labelled)

    verified_block = None
    if n_labelled:
        keys = (
            [f"hit@{k}" for k in K_VALUES]
            + [f"recall@{k}" for k in K_VALUES]
            + [f"precision@{k}" for k in K_VALUES]
            + ["mrr", f"ndcg@{NDCG_K}", "pool_recall", "pool_hit"]
        )
        verified_block = {
            key: round(_mean([r["verified"][key] for r in labelled]), 3)
            for key in keys
        }
        # Confidence calibration against ground truth: is a claimed 90% match
        # right 90% of the time?
        pairs = [(r["confidence"], r["verified"]["hit@1"]) for r in labelled]
        verified_block["ece"] = round(expected_calibration_error(pairs), 3)
        verified_block["ece_bins"] = ECE_BINS
        verified_block["mean_confidence"] = round(_mean([c for c, _ in pairs]), 3)
        verified_block["n_queries"] = n_labelled
        # Ranking headroom: how much of the pool_hit rate ranking converts into
        # a top-1 hit. Low value => the ranker is the bottleneck, not the
        # scrapers. This is the single most actionable number in the report.
        pool_hit = verified_block["pool_hit"]
        verified_block["ranking_conversion"] = (
            round(verified_block["hit@1"] / pool_hit, 3) if pool_hit > 0 else None
        )

    visual = [r for r in per_query if r.get("visual_query")]

    return {
        "verified": verified_block,
        "ground_truth_coverage": round(n_labelled / n, 3),
        # Renamed from `success_rate`, which read as an accuracy figure but was
        # `1.0 if best else 0.0` — i.e. purely "the pipeline returned something
        # and did not crash". It says nothing about correctness.
        "pipeline_completion_rate": round(_mean([r["pipeline_completed"] for r in per_query]), 3),
        "self_graded_proxy": {
            "warning": ("Computed from the system's own FARS scores. A "
                        "self-consistency diagnostic, NOT accuracy. Never quote."),
            **{key: round(_mean([r["proxy"][key] for r in per_query]), 3)
               for key in (f"hit@{k}" for k in K_VALUES)},
        },
        "mean_confidence": round(_mean([r["confidence"] for r in per_query]), 3),
        "latency_seconds": {
            "mean": round(_mean(times), 1),
            "p50": round(_percentile(times, 50), 1),
            "p95": round(_percentile(times, 95), 1),
            "max": round(max(times), 1) if times else 0.0,
        },
        "stage_latency": _stage_breakdown(per_query),
        "verify_cost": _verify_cost(per_query),
        "query_mix": {
            "total": len(per_query),
            "visual_queries": len(visual),
            "text_only_queries": len(per_query) - len(visual),
            "mean_pool_size": round(_mean([r["pool_size"] for r in per_query]), 1),
        },
    }


def _headline(metrics: dict):
    """The comparable primary number: verified hit@1, or None.

    Returns None — rather than silently falling back to the self-graded proxy —
    when there is no ground truth. The old fallback is how a self-graded 0.9
    ended up rendered as "90% match confidence" on the landing page."""
    v = metrics.get("verified")
    return v["hit@1"] if v else None


# --------------------------------------------------------------------------- #
# Suite
# --------------------------------------------------------------------------- #

async def run_evaluation_suite():
    # Ensure the pipeline's own logs are visible. Only main.py configures the
    # `app` logger, so a run started from the CLI (rather than via
    # POST /api/benchmark/run) would otherwise drop every INFO line — including
    # which embedding model loaded and whether the calibration was applied.
    try:
        from app.core.logging_config import configure_logging
        configure_logging()
    except Exception:
        pass

    print("Starting live benchmark evaluation suite (honest metrics, no floors)...")

    if not os.path.exists(TEST_QUERIES_PATH):
        print("Test queries file not found!")
        return

    with open(TEST_QUERIES_PATH, "r") as f:
        queries = json.load(f)
    n = len(queries)

    # Which policy a single-pass run uses. Defaults to the deterministic ladder so
    # a plain benchmark stays reproducible; set FSA_SEARCH_STRATEGY=agent to
    # measure the agent alone.
    default_strategy = (os.environ.get("FSA_SEARCH_STRATEGY") or "ladder").lower()

    # ---- A/B 1: retrieval POLICY (deterministic ladder vs tool-calling agent) --
    # This is the comparison that matters most: both policies drive the identical
    # run_round() primitive, so any difference is attributable to the decisions
    # about WHAT TO SEARCH, not to scoring. Enabled with FSA_BENCHMARK_AB=strategy
    # because it doubles runtime and needs a configured VLM.
    from app.core.config import get_openai_client
    ab_strategy = None
    if os.environ.get("FSA_BENCHMARK_AB") == "strategy":
        if get_openai_client() is None:
            print("Strategy A/B requested but no VLM is configured — skipping "
                  "(the agent policy needs tool calling).")
        else:
            print("Running strategy A/B: ladder, then agent.")
            per_query_ladder = await run_pass(queries, strategy="ladder")
            metrics_ladder = aggregate(per_query_ladder)
            per_query_agent = await run_pass(queries, strategy="agent")
            metrics_agent = aggregate(per_query_agent)

            h_ladder, h_agent = _headline(metrics_ladder), _headline(metrics_agent)
            # How often the agent policy actually ran vs fell back to the ladder.
            fell_back = sum(1 for r in per_query_agent
                            if (r.get("strategy") or "").endswith("ladder-fallback"))
            ab_strategy = {
                "ladder": metrics_ladder,
                "agent": metrics_agent,
                "headline_metric": "verified_hit@1",
                "lift": (round(h_agent - h_ladder, 3)
                         if (h_agent is not None and h_ladder is not None) else None),
                "lift_available": h_agent is not None and h_ladder is not None,
                "agent_fell_back_on": fell_back,
                "agent_queries": len(per_query_agent),
                "note": ("Both policies drive the same run_round() scoring primitive, "
                         "so the difference is attributable to query selection. "
                         "The agent runs with a SMALLER retrieval budget "
                         "(6 searches) than the ladder (up to 9 rounds)."),
            }
            # Report the agent pass as primary when the A/B ran.
            per_query = per_query_agent
            primary_metrics = metrics_agent

    # ---- A/B 2: own visual index OFF vs ON ------------------------------------
    from app.tools.search.visual import index_source
    index_source.set_enabled(None)  # env-based
    index_available = index_source.get_default_source() is not None

    ab_block = None
    if ab_strategy is not None:
        # Already did a two-pass run; a third and fourth pass is not worth the
        # latency. The index A/B stays available on its own.
        print("Skipping the index A/B (the strategy A/B already ran two passes).")
    elif index_available:
        print("Visual index detected -> running A/B (index OFF, then index ON).")
        index_source.set_enabled(False)
        metrics_off = aggregate(await run_pass(queries))

        index_source.set_enabled(True)
        per_query = await run_pass(queries)
        metrics_on = aggregate(per_query)

        index_source.set_enabled(None)  # restore

        headline_off, headline_on = _headline(metrics_off), _headline(metrics_on)
        ab_block = {
            "index_off": metrics_off,
            "index_on": metrics_on,
            "headline_metric": "verified_hit@1",
            # Lift is only meaningful between two ground-truth numbers. Without
            # labels there is nothing honest to subtract, so it stays null
            # instead of differencing two self-graded scores.
            "lift": (round(headline_on - headline_off, 3)
                     if (headline_on is not None and headline_off is not None) else None),
            "lift_available": headline_on is not None and headline_off is not None,
        }
        primary_metrics = metrics_on
    elif ab_strategy is None:
        print("No visual index -> single pass (text + visual re-rank only).")
        per_query = await run_pass(queries, strategy=default_strategy)
        primary_metrics = aggregate(per_query)

    n_labelled = sum(1 for r in per_query if r.get("has_labels"))
    n_visual = sum(1 for r in per_query if r.get("visual_query"))
    prov = runtime_provenance(confidence_threshold=PRODUCTION_CONFIDENCE_THRESHOLD)
    # Which retrieval policy produced these numbers. Without this a ladder result
    # and an agent result are indistinguishable in the file.
    prov["search_strategy"] = ("agent+ladder A/B" if ab_strategy
                               else default_strategy)
    if ab_strategy:
        prov["agent_budget"] = {"max_steps": _AGENT_MAX_STEPS,
                                "max_search_calls": _AGENT_MAX_SEARCH_CALLS}
        # Agent runs call an LLM per step, so they are NOT bit-reproducible even at
        # temperature 0. Say so rather than implying the numbers are exact.
        prov["reproducibility"] = ("agent passes involve per-step LLM calls; "
                                   "temperature is 0 but results may vary between runs")

    notes = [
        f"Ground truth: {n_labelled}/{n} queries have human labels "
        f"(known_product_urls / related_product_urls).",
        f"Visual coverage: {n_visual}/{n} queries supplied a reference image; "
        f"the remaining {n - n_visual} exercised text retrieval only.",
        "Verified metrics treat any UNLABELLED retrieved product as irrelevant, "
        "so they are a lower bound on true performance.",
        "self_graded_proxy is computed from the system's own FARS scores. It is a "
        "consistency diagnostic, not accuracy, and is never used as the headline.",
    ]
    manual_baselines = load_manual_baselines()
    if manual_baselines:
        notes.append(
            f"Baseline numbers ({', '.join(sorted(manual_baselines))}) were measured "
            "MANUALLY per the BENCHMARK.md protocol and loaded from "
            "benchmark/baselines.json — they are human judgments, not scripted runs."
        )
    else:
        notes.append(
            "No Google Lens / marketplace baseline numbers are included because they "
            "cannot be scripted; measure manually per BENCHMARK.md and record them "
            "in benchmark/baselines.json."
        )
    if n_labelled == 0:
        notes.insert(0, "NO VERIFIED ACCURACY IS AVAILABLE IN THIS RUN. Every "
                        "accuracy-shaped number below is self-graded. Label "
                        "known_product_urls in test_queries.json (see "
                        "backend/scripts/label_ui.py) to obtain real metrics.")
    if prov.get("visual_calibration", "").startswith("linear-default"):
        notes.append(f"Visual scores used {prov['visual_calibration']}.")

    report = {
        "status": "success",
        "timestamp": datetime.now().astimezone().isoformat(),
        "provenance": prov,
        "metrics": {"Fashion Search Agent": primary_metrics},
        "ab_index": ab_block,        # null when no index; else off/on/lift
        "ab_strategy": ab_strategy,  # null unless FSA_BENCHMARK_AB=strategy
        "baselines": manual_baselines,
        "honesty_notes": notes,
        "per_query": per_query,
        "details": f"Evaluation ran live on {n} queries with real scraping and real visual comparisons.",
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(report, f, indent=2)

    _print_summary(primary_metrics, ab_block, n_labelled, n)


def _print_summary(metrics: dict, ab_block, n_labelled: int, n: int):
    v = metrics.get("verified")
    lat = metrics["latency_seconds"]
    if v:
        print(f"\nBenchmark complete — VERIFIED on {n_labelled}/{n} labelled queries:")
        print(f"  hit@1 {v['hit@1']:.0%}   hit@5 {v['hit@5']:.0%}   "
              f"MRR {v['mrr']:.3f}   nDCG@{NDCG_K} {v[f'ndcg@{NDCG_K}']:.3f}")
        print(f"  retrieval: pool_hit {v['pool_hit']:.0%}"
              + (f" -> ranking converts {v['ranking_conversion']:.0%} of it to top-1"
                 if v.get("ranking_conversion") is not None else ""))
        print(f"  confidence calibration: ECE {v['ece']:.3f} over {v['ece_bins']} bins "
              f"(mean confidence {v['mean_confidence']:.0%} vs hit@1 {v['hit@1']:.0%})")
    else:
        print(f"\nBenchmark complete — NO VERIFIED ACCURACY ({n_labelled}/{n} queries labelled).")
        print("  Only the self-graded proxy was computable. It is not accuracy and "
              "must not be quoted as such.")
        print(f"  self_graded_proxy hit@1: {metrics['self_graded_proxy']['hit@1']:.0%}")
        print("  -> label known_product_urls in benchmark/test_queries.json for real metrics.")
    print(f"  latency: p50 {lat['p50']}s   p95 {lat['p95']}s   mean {lat['mean']}s")

    # Stage breakdown, sorted slowest-first. This is the actionable half of the
    # latency report: p95 alone tells you the search is slow, this tells you what
    # to fix, and `calls`/`items` tell you whether the fix is fewer calls or a
    # faster call.
    sb = metrics.get("stage_latency") or {}
    if sb.get("available"):
        print(f"  stage breakdown (occupancy over {sb['queries_measured']} queries, "
              f"coverage {sb['coverage']:.2f}x wall-clock):")
        for name, st in sb["stages"].items():
            print(f"    {name:<12} {st['total_s']:>8.1f}s total  {st['share']:>6.1%}  "
                  f"p50 {st['p50_s']:>6.1f}s  p95 {st['p95_s']:>6.1f}s  "
                  f"{st['calls']:>4} calls  {st['items']:>5} items")
        print(f"    -> slowest stage: {sb['slowest_stage']}")

    vc = metrics.get("verify_cost") or {}
    if vc:
        rate = ("n/a" if vc.get("cache_hit_rate") is None
                else f"{vc['cache_hit_rate']:.0%}")
        print(f"  verification cost: {vc['api_calls']} API call(s) "
              f"({vc['api_calls_per_query']}/query), cache hit rate {rate} "
              f"over {vc['verdicts_served']} verdict(s); "
              f"{vc['cache_entries']} cached total"
              + ("" if vc.get("cache_enabled") else "  [CACHE DISABLED]"))
        if vc.get("skipped_breaker"):
            # Said loudly: a pass that ran with verification disabled is a pass
            # whose relevance numbers describe a degraded ranker.
            print(f"  !! {vc['skipped_breaker']} candidate(s) went UNVERIFIED — the "
                  f"provider was rate-limited and the circuit breaker skipped them.")
            print(f"     Relevance numbers from this pass describe the embedding-only "
                  f"ranker, not the full cascade. Re-run with quota available.")

    mix = metrics["query_mix"]
    print(f"  query mix: {mix['visual_queries']} visual / {mix['text_only_queries']} text-only, "
          f"mean pool {mix['mean_pool_size']} candidates")
    if ab_block and not ab_block.get("lift_available"):
        print("  A/B index lift not reported: requires ground-truth labels on both passes.")


def run_evaluation_suite_sync():
    """Sync wrapper for BackgroundTasks"""
    asyncio.run(run_evaluation_suite())
