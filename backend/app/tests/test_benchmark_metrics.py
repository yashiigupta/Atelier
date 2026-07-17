"""
Tests for the benchmark's measurement layer.

These exist because the evaluation code was previously the least-tested and
most-quoted part of the project: a self-graded score was being rendered as
"90% match confidence" on the landing page, and the metric that produced it
contained a condition that could never fail. Metric code needs tests at least
as much as product code — a silently wrong metric is worse than no metric.
"""

import os
import sys
import unittest

# benchmark/ lives at the repo root, but tests run with backend/ on sys.path.
_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from benchmark.benchmark_runner import (  # noqa: E402
    GRADE_EXACT, GRADE_RELATED, K_VALUES, NDCG_K,
    aggregate, build_label_map, expected_calibration_error, hit_at_k,
    ndcg_at_k, precision_at_k, proxy_relevant, recall_at_k, reciprocal_rank,
    _error_row, _headline, _norm_url, _percentile, _stage_breakdown, _verify_cost,
)
from app.core.timing import SpanRecorder  # noqa: E402
from app.schemas.fashion import ClothingItem, FARSSubScores, Product, ProductMatch  # noqa: E402


def _match(url: str, fars: float = 0.9, color: float = 1.0) -> ProductMatch:
    return ProductMatch(
        product=Product(title="t", brand="b", price=100.0, url=url,
                        image_url="i", marketplace="Amazon"),
        fars_score=fars,
        sub_scores=FARSSubScores(visual=fars, color=color, fabric=0.5, pattern=0.5,
                                 fit=0.5, price=1.0, availability=1.0, total=fars),
        explanation="",
    )


class TestLabelMapping(unittest.TestCase):
    def test_tracking_params_are_stripped(self):
        # Flipkart URLs carry per-fetch session ids; a label could never match
        # without normalization.
        self.assertEqual(
            _norm_url("https://flipkart.com/p/itm1?ssid=abc123&srno=s_1_22"),
            "https://flipkart.com/p/itm1",
        )
        self.assertEqual(_norm_url("https://a.com/x/"), "https://a.com/x")

    def test_exact_grade_wins_over_related(self):
        labels = build_label_map({
            "known_product_urls": ["https://a/x"],
            "related_product_urls": ["https://a/x", "https://a/y"],
        })
        self.assertEqual(labels["https://a/x"], GRADE_EXACT)
        self.assertEqual(labels["https://a/y"], GRADE_RELATED)

    def test_unlabelled_query_yields_no_labels(self):
        self.assertEqual(build_label_map({"known_product_urls": [],
                                          "related_product_urls": []}), {})


class TestRankingMetrics(unittest.TestCase):
    # One exact at rank 2, one related at rank 4, one relevant never retrieved.
    GRADES = [0, GRADE_EXACT, 0, GRADE_RELATED, 0, 0]
    N_RELEVANT = 3

    def test_hit_at_k(self):
        self.assertEqual(hit_at_k(self.GRADES, 1), 0.0)
        self.assertEqual(hit_at_k(self.GRADES, 5), 1.0)

    def test_recall_is_a_fraction_of_the_known_relevant_set(self):
        self.assertAlmostEqual(recall_at_k(self.GRADES, self.N_RELEVANT, 5), 2 / 3, places=3)
        self.assertAlmostEqual(recall_at_k(self.GRADES, self.N_RELEVANT, 1), 0.0, places=3)

    def test_precision_denominator_is_k_not_list_length(self):
        # Returning 3 results and getting 1 right is P@5 = 0.2, not 0.33. The
        # old implementation divided by len(ranked[:5]) and overstated on short
        # result lists.
        short = [GRADE_EXACT, 0, 0]
        self.assertAlmostEqual(precision_at_k(short, 5), 0.2, places=3)

    def test_mrr_uses_first_relevant_rank(self):
        self.assertAlmostEqual(reciprocal_rank(self.GRADES), 0.5, places=3)
        self.assertEqual(reciprocal_rank([0, 0, 0]), 0.0)
        self.assertEqual(reciprocal_rank([GRADE_RELATED]), 1.0)

    def test_ndcg_rewards_putting_the_exact_match_first(self):
        all_grades = [GRADE_EXACT, GRADE_RELATED]
        good = ndcg_at_k([GRADE_EXACT, GRADE_RELATED], all_grades, NDCG_K)
        bad = ndcg_at_k([GRADE_RELATED, GRADE_EXACT], all_grades, NDCG_K)
        self.assertAlmostEqual(good, 1.0, places=6)
        self.assertLess(bad, good)

    def test_ndcg_is_zero_when_nothing_relevant_is_labelled(self):
        self.assertEqual(ndcg_at_k([0, 0], [], NDCG_K), 0.0)


class TestCalibration(unittest.TestCase):
    def test_multi_bin_ece_catches_what_single_bin_hides(self):
        # Overconfident-and-wrong plus underconfident-and-right. Constructed so
        # the aggregate means cancel exactly, which is the blind spot of the old
        # single-bin |mean_confidence - accuracy|.
        pairs = [(0.9, 0.0)] * 5 + [(0.1, 1.0)] * 5
        mean_conf = sum(c for c, _ in pairs) / len(pairs)
        acc = sum(a for _, a in pairs) / len(pairs)
        self.assertAlmostEqual(abs(mean_conf - acc), 0.0, places=6,
                               msg="test fixture should cancel under single-bin")
        self.assertGreater(expected_calibration_error(pairs), 0.5)

    def test_perfect_calibration_is_zero(self):
        self.assertAlmostEqual(
            expected_calibration_error([(0.95, 1.0)] * 10), 0.05, places=2)

    def test_empty_input(self):
        self.assertEqual(expected_calibration_error([]), 0.0)


class TestProxyIsNotTautological(unittest.TestCase):
    def test_proxy_can_actually_return_false(self):
        # The removed category_matches condition could never fail, because
        # worker.apply_gates applies the identical check before scoring. What
        # remains must at least be capable of rejecting something.
        q = ClothingItem(id=1, category="Kurti", color="Blue", confidence=1.0)
        self.assertTrue(proxy_relevant(q, _match("https://a/1", fars=0.9, color=1.0)))
        self.assertFalse(proxy_relevant(q, _match("https://a/2", fars=0.9, color=0.5)))
        self.assertFalse(proxy_relevant(q, _match("https://a/3", fars=0.2, color=1.0)))

    def test_proxy_threshold_is_decoupled_from_the_rankers_constant(self):
        # worker._select_color_aware promotes candidates over a 0.7 colour
        # sub-score. A proxy gated at 0.7 would be scoring the ranker against
        # the constant it optimizes toward.
        from benchmark.benchmark_runner import PROXY_COLOR_MIN
        self.assertNotEqual(PROXY_COLOR_MIN, 0.7)
        q = ClothingItem(id=1, category="Kurti", color="Blue", confidence=1.0)
        self.assertFalse(proxy_relevant(q, _match("https://a/4", fars=0.9, color=0.7)))


class TestHeadlineNeverFallsBackToSelfGrading(unittest.TestCase):
    def test_headline_is_none_without_ground_truth(self):
        # This fallback is how a self-graded 0.9 became "90%" on the landing
        # page. It must return None instead.
        self.assertIsNone(_headline({"verified": None,
                                     "self_graded_proxy": {"hit@1": 0.9}}))

    def test_headline_uses_verified_hit_at_1_when_available(self):
        self.assertEqual(_headline({"verified": {"hit@1": 0.42}}), 0.42)


class TestAggregation(unittest.TestCase):
    def _row(self, qid, verified, conf, elapsed=10.0, completed=1.0):
        return {
            "query_id": qid, "elapsed": elapsed, "visual_query": True,
            "pool_size": 100, "has_labels": True, "labelled_total": 1,
            "proxy": {f"hit@{k}": 1.0 for k in K_VALUES},
            "verified": verified, "confidence": conf,
            "pipeline_completed": completed, "best_product": None,
        }

    def _verified(self, hit1, pool_hit):
        return {
            **{f"hit@{k}": hit1 for k in K_VALUES},
            **{f"recall@{k}": hit1 for k in K_VALUES},
            **{f"precision@{k}": hit1 for k in K_VALUES},
            "mrr": hit1, f"ndcg@{NDCG_K}": hit1,
            "pool_recall": pool_hit, "pool_hit": pool_hit,
        }

    def test_ranking_conversion_separates_retrieval_from_ranking(self):
        # Found in the pool every time, ranked #1 half the time => the ranker is
        # the bottleneck, and the number must say so.
        rows = [self._row(1, self._verified(1.0, 1.0), 0.9),
                self._row(2, self._verified(0.0, 1.0), 0.9)]
        v = aggregate(rows)["verified"]
        self.assertEqual(v["pool_hit"], 1.0)
        self.assertEqual(v["hit@1"], 0.5)
        self.assertEqual(v["ranking_conversion"], 0.5)

    def test_ranking_conversion_is_none_when_nothing_was_retrieved(self):
        rows = [self._row(1, self._verified(0.0, 0.0), 0.9)]
        self.assertIsNone(aggregate(rows)["verified"]["ranking_conversion"])

    def test_crashed_labelled_query_still_counts_against_accuracy(self):
        # The old error row set has_labels=False even for a labelled query,
        # silently dropping it from the verified denominator while still
        # counting it as a zero in the proxy denominator. Errors could only ever
        # hurt the diagnostic, never the headline.
        good = self._row(1, self._verified(1.0, 1.0), 0.9)
        crashed = _error_row(
            {"query_id": 2, "known_product_urls": ["https://a/x"],
             "query_image_url": "u"}, "boom")
        self.assertTrue(crashed["has_labels"])
        v = aggregate([good, crashed])["verified"]
        self.assertEqual(v["n_queries"], 2)
        self.assertEqual(v["hit@1"], 0.5)

    def test_unlabelled_run_produces_no_verified_block(self):
        row = self._row(1, None, 0.9)
        row["has_labels"] = False
        row["labelled_total"] = 0
        m = aggregate([row])
        self.assertIsNone(m["verified"])
        self.assertEqual(m["ground_truth_coverage"], 0.0)
        self.assertIn("warning", m["self_graded_proxy"])

    def test_completion_rate_is_not_named_like_accuracy(self):
        # `success_rate` was `1.0 if best else 0.0` — purely "did not crash".
        m = aggregate([self._row(1, self._verified(0.0, 0.0), 0.0, completed=1.0)])
        self.assertEqual(m["pipeline_completion_rate"], 1.0)
        self.assertNotIn("success_rate", m)

    def test_latency_reports_percentiles_not_just_the_mean(self):
        rows = [self._row(i, self._verified(1.0, 1.0), 0.9, elapsed=float(i))
                for i in range(1, 101)]
        lat = aggregate(rows)["latency_seconds"]
        self.assertEqual(lat["p50"], 50.0)
        self.assertEqual(lat["p95"], 95.0)
        self.assertEqual(lat["max"], 100.0)

    def test_query_mix_distinguishes_visual_from_text_only(self):
        # Six of the ten original test queries had no image, so text-only
        # retrieval was being reported under a visual-search benchmark.
        visual = self._row(1, self._verified(1.0, 1.0), 0.9)
        text = self._row(2, self._verified(1.0, 1.0), 0.9)
        text["visual_query"] = False
        mix = aggregate([visual, text])["query_mix"]
        self.assertEqual(mix["visual_queries"], 1)
        self.assertEqual(mix["text_only_queries"], 1)


class _FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


def _snapshot(stage_seconds: dict, wall: float, items: int = 0) -> dict:
    """A stage snapshot with exact, injected durations."""
    clock = _FakeClock()
    rec = SpanRecorder(clock=clock)
    for stage, secs in stage_seconds.items():
        with rec.span(stage, items=items):
            clock.advance(secs)
    clock.advance(max(0.0, wall - clock.t))
    return rec.snapshot()


class TestStageBreakdown(unittest.TestCase):
    """The stage breakdown is what turns 'p95 is 170s' into 'fix the scrapers'.
    A wrong breakdown sends optimisation effort at the wrong stage, so it needs
    the same scrutiny as the accuracy metrics."""

    def _row(self, snapshot, elapsed=10.0):
        return {"query_id": 1, "elapsed": elapsed, "visual_query": True,
                "pool_size": 10, "has_labels": False, "labelled_total": 0,
                "proxy": {f"hit@{k}": 0.0 for k in K_VALUES}, "verified": None,
                "confidence": 0.0, "pipeline_completed": 1.0, "best_product": None,
                "stages": snapshot,
                "verify_cost": {"api_calls": 0, "cache_hits": 0, "cache_misses": 0}}

    def test_the_slowest_stage_is_identified(self):
        rows = [self._row(_snapshot({"scrape": 30.0, "verify": 5.0}, 40.0))]
        self.assertEqual(_stage_breakdown(rows)["slowest_stage"], "scrape")

    def test_stages_are_ranked_slowest_first(self):
        rows = [self._row(_snapshot({"embed": 1.0, "scrape": 9.0, "verify": 4.0}, 15.0))]
        self.assertEqual(list(_stage_breakdown(rows)["stages"]),
                         ["scrape", "verify", "embed"])

    def test_totals_are_summed_across_queries(self):
        rows = [self._row(_snapshot({"scrape": 10.0}, 20.0)),
                self._row(_snapshot({"scrape": 30.0}, 40.0))]
        self.assertEqual(_stage_breakdown(rows)["stages"]["scrape"]["total_s"], 40.0)

    def test_percentiles_describe_variability_not_just_the_total(self):
        """A stage with a small mean and a large p95 is a tail problem — one
        bot-walled scrape — which wants a different fix from a slow average."""
        rows = [self._row(_snapshot({"scrape": 1.0}, 2.0)) for _ in range(9)]
        rows.append(self._row(_snapshot({"scrape": 60.0}, 61.0)))
        stage = _stage_breakdown(rows)["stages"]["scrape"]
        self.assertEqual(stage["p50_s"], 1.0)
        self.assertEqual(stage["p95_s"], 60.0)
        self.assertGreater(stage["p95_s"], stage["mean_s"] * 5)

    def test_a_crashed_query_does_not_dilute_the_shares(self):
        """An error row has no stage data. Counting its wall-clock in the
        denominator would shrink every share and hide the real bottleneck."""
        crashed = self._row(None, elapsed=0.0)
        good = self._row(_snapshot({"scrape": 8.0}, 10.0))
        sb = _stage_breakdown([crashed, good])
        self.assertEqual(sb["queries_measured"], 1)
        self.assertEqual(sb["stages"]["scrape"]["share"], 0.8)

    def test_queries_touching_a_stage_is_counted_separately(self):
        """A stage that only ran for one query out of ten has a misleading mean
        unless you can see how many queries it touched."""
        rows = [self._row(_snapshot({"scrape": 2.0}, 4.0)),
                self._row(_snapshot({"scrape": 2.0, "index": 6.0}, 10.0))]
        stages = _stage_breakdown(rows)["stages"]
        self.assertEqual(stages["index"]["queries_touching"], 1)
        self.assertEqual(stages["scrape"]["queries_touching"], 2)

    def test_no_stage_data_at_all_reports_unavailable(self):
        sb = _stage_breakdown([self._row(None), self._row(None)])
        self.assertFalse(sb["available"])
        self.assertIn("No stage data", sb["note"])

    def test_an_empty_pass_does_not_raise(self):
        self.assertFalse(_stage_breakdown([])["available"])

    def test_coverage_is_reported_so_unspanned_time_is_visible(self):
        rows = [self._row(_snapshot({"scrape": 5.0}, 20.0))]
        self.assertEqual(_stage_breakdown(rows)["coverage"], 0.25)

    def test_items_are_carried_through(self):
        rows = [self._row(_snapshot({"embed": 1.0}, 2.0, items=120))]
        self.assertEqual(_stage_breakdown(rows)["stages"]["embed"]["items"], 120)


class TestVerifyCost(unittest.TestCase):
    """API calls are the unit that maps to quota and money, so this block is the
    cost half of the cascade story."""

    def setUp(self):
        # _verify_cost reads the process-wide cache singleton for its entry
        # count. Without this the test would load the developer's real, growing
        # verdict file — slow, order-dependent, and it would leave the singleton
        # pointed at real data for every later test.
        import shutil
        import tempfile
        from app.tools.vision import verdict_cache
        self._prev = os.environ.get("FSA_VERDICT_CACHE_PATH")
        tmp = tempfile.mkdtemp()
        os.environ["FSA_VERDICT_CACHE_PATH"] = os.path.join(tmp, "v.jsonl")
        verdict_cache.reset_verdict_cache()

        def restore():
            if self._prev is None:
                os.environ.pop("FSA_VERDICT_CACHE_PATH", None)
            else:
                os.environ["FSA_VERDICT_CACHE_PATH"] = self._prev
            verdict_cache.reset_verdict_cache()
            shutil.rmtree(tmp, ignore_errors=True)

        self.addCleanup(restore)

    def _row(self, calls, hits, misses):
        return {"verify_cost": {"api_calls": calls, "cache_hits": hits,
                                "cache_misses": misses}}

    def test_api_calls_are_summed(self):
        cost = _verify_cost([self._row(2, 0, 6), self._row(3, 0, 9)])
        self.assertEqual(cost["api_calls"], 5)

    def test_calls_per_query_normalises_by_the_pass_size(self):
        cost = _verify_cost([self._row(2, 0, 0), self._row(4, 0, 0)])
        self.assertEqual(cost["api_calls_per_query"], 3.0)

    def test_the_hit_rate_is_the_affordability_number(self):
        cost = _verify_cost([self._row(1, 6, 2)])
        self.assertEqual(cost["cache_hit_rate"], 0.75)

    def test_no_verdicts_gives_no_hit_rate_rather_than_zero(self):
        """0% would read as 'the cache is failing'; None says 'nothing was
        verified', which is a different situation entirely."""
        self.assertIsNone(_verify_cost([self._row(0, 0, 0)])["cache_hit_rate"])

    def test_an_empty_pass_does_not_divide_by_zero(self):
        self.assertEqual(_verify_cost([])["api_calls_per_query"], 0.0)

    def test_rows_without_a_cost_block_are_tolerated(self):
        self.assertEqual(_verify_cost([{}, self._row(2, 0, 0)])["api_calls"], 2)

    def test_the_cache_enabled_flag_is_surfaced(self):
        """A run with the cache off must say so, or its call count looks like a
        regression against a cached run."""
        self.assertIn("cache_enabled", _verify_cost([self._row(1, 0, 1)]))


class TestPercentile(unittest.TestCase):
    def test_edges(self):
        self.assertEqual(_percentile([], 50), 0.0)
        self.assertEqual(_percentile([7.0], 95), 7.0)
        self.assertEqual(_percentile([1.0, 2.0], 100), 2.0)


class TestProvenance(unittest.TestCase):
    def test_fingerprint_is_stable_and_changes_with_scoring_code(self):
        from app.core.provenance import SCORING_SOURCES, code_fingerprint
        first = code_fingerprint()
        self.assertEqual(first, code_fingerprint(), "fingerprint must be deterministic")
        self.assertEqual(len(first), 16)
        # fars.py governs what every number means, so it must be covered.
        self.assertTrue(any(p.endswith(os.path.join("ranking", "fars.py"))
                            for p in SCORING_SOURCES))

    def test_stale_results_are_flagged_not_served_as_success(self):
        from app.api.benchmark import _annotate_staleness
        unstamped = _annotate_staleness({"status": "success", "metrics": {}})
        self.assertEqual(unstamped["status"], "stale")
        self.assertEqual(unstamped["staleness"]["state"], "unverifiable")

        mismatched = _annotate_staleness({
            "status": "success", "metrics": {},
            "provenance": {"code_fingerprint": "0000000000000000"},
        })
        self.assertEqual(mismatched["status"], "stale")
        self.assertEqual(mismatched["staleness"]["state"], "stale")

    def test_current_results_are_not_flagged(self):
        from app.api.benchmark import _annotate_staleness
        from app.core.provenance import code_fingerprint
        fresh = _annotate_staleness({
            "status": "success", "metrics": {},
            "provenance": {"code_fingerprint": code_fingerprint()},
        })
        self.assertEqual(fresh["status"], "success")
        self.assertEqual(fresh["staleness"]["state"], "current")


class TestManualBaselines(unittest.TestCase):
    """baselines.json persistence — the runner must never wipe hand-measured
    numbers (it previously hardcoded `"baselines": {}` on every run)."""

    def test_missing_file_yields_empty_dict(self):
        from benchmark.benchmark_runner import load_manual_baselines
        self.assertEqual(load_manual_baselines("/nonexistent/baselines.json"), {})

    def test_entries_pass_through_with_source_and_underscore_keys_skipped(self):
        import json as _json
        import tempfile
        from benchmark.benchmark_runner import load_manual_baselines
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            _json.dump({
                "_instructions": ["ignored"],
                "Google Lens": {"top1": 0.5, "top3": 0.75, "n_queries": 4},
            }, f)
            path = f.name
        try:
            out = load_manual_baselines(path)
            self.assertEqual(list(out), ["Google Lens"])
            self.assertEqual(out["Google Lens"]["top1"], 0.5)
            self.assertIn("manual measurement", out["Google Lens"]["source"])
        finally:
            os.unlink(path)

    def test_malformed_file_raises_instead_of_dropping_data(self):
        import tempfile
        from benchmark.benchmark_runner import load_manual_baselines
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            f.write('["not", "a", "dict"]')
            path = f.name
        try:
            with self.assertRaises(ValueError):
                load_manual_baselines(path)
        finally:
            os.unlink(path)

    def test_shipped_file_loads_and_annotates_source(self):
        # The committed benchmark/baselines.json must always load cleanly;
        # any real (non-"_") entry must carry the manual-measurement stamp.
        from benchmark.benchmark_runner import BASELINES_PATH, load_manual_baselines
        if os.path.exists(BASELINES_PATH):
            out = load_manual_baselines()
            for name, entry in out.items():
                self.assertFalse(name.startswith("_"))
                self.assertIn("manual measurement", entry["source"])


if __name__ == "__main__":
    unittest.main()
