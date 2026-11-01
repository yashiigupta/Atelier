"""
Tests for the benchmark's run plumbing: which queries run (splits), and how the
ladder-vs-agent A/B is compared (paired per query, exact sign test).

Offline and deterministic — no scraping, no VLM. The paired comparison is the
number quoted for the A/B, so it gets the same scrutiny as the metrics.
"""

import os
import sys
import tempfile
import unittest
from unittest import mock

# benchmark/ lives at the repo root, but tests run with backend/ on sys.path.
_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from benchmark.benchmark_runner import (  # noqa: E402
    K_VALUES, NDCG_K, QUERY_SPLITS, judged_urls, load_queries,
    missing_local_images, paired_comparison, selected_splits, sign_test_p,
    split_metrics,
)


def _row(qid, split="catalog", hit1=0.0, mrr=0.0, labelled=True,
         strategy="ladder", top1_judged=True, replay_misses=0):
    verified = None
    if labelled:
        verified = {
            **{f"hit@{k}": hit1 for k in K_VALUES},
            **{f"recall@{k}": hit1 for k in K_VALUES},
            **{f"precision@{k}": hit1 for k in K_VALUES},
            "mrr": mrr, f"ndcg@{NDCG_K}": hit1,
            "pool_recall": hit1, "pool_hit": hit1,
        }
    return {
        "query_id": qid, "split": split, "elapsed": 1.0, "visual_query": True,
        "pool_size": 10, "strategy": strategy, "searches_run": 3,
        "replay_misses": replay_misses, "top1_judged": top1_judged,
        "has_labels": labelled, "labelled_total": 1 if labelled else 0,
        "proxy": {f"hit@{k}": 0.0 for k in K_VALUES},
        "verified": verified, "confidence": 0.5,
        "pipeline_completed": 1.0, "best_product": None,
    }


class TestQuerySplits(unittest.TestCase):
    def test_all_splits_load_25_queries_with_unique_ids(self):
        queries = load_queries(list(QUERY_SPLITS))
        self.assertEqual(len(queries), 25)
        splits = [q["split"] for q in queries]
        self.assertEqual(splits.count("catalog"), 10)
        self.assertEqual(splits.count("realworld"), 15)
        self.assertEqual(len({q["query_id"] for q in queries}), 25)

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            load_queries(["catalog", "catalog"])

    def test_missing_local_images_skips_urls_and_reports_missing_files(self):
        with tempfile.NamedTemporaryFile(suffix=".jpg") as present:
            queries = [
                {"query_image_url": "https://example.com/a.jpg"},
                {"query_image_url": None},
                {"query_image_url": present.name},  # absolute, exists
                {"query_image_url": "test_images/definitely_missing_q99.jpg"},
            ]
            self.assertEqual(missing_local_images(queries),
                             ["test_images/definitely_missing_q99.jpg"])

    def test_selected_splits(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FSA_BENCHMARK_SPLITS", None)
            self.assertEqual(selected_splits(), ["catalog"])
        with mock.patch.dict(os.environ, {"FSA_BENCHMARK_SPLITS": "all"}):
            self.assertEqual(selected_splits(), list(QUERY_SPLITS))
        with mock.patch.dict(os.environ, {"FSA_BENCHMARK_SPLITS": "realworld, catalog"}):
            self.assertEqual(selected_splits(), ["realworld", "catalog"])
        with mock.patch.dict(os.environ, {"FSA_BENCHMARK_SPLITS": "catalog,typo"}):
            with self.assertRaises(ValueError):
                selected_splits()


class TestJudgedUrls(unittest.TestCase):
    def test_judged_irrelevant_urls_are_normalised_like_labels(self):
        judged = judged_urls({
            "known_product_urls": ["https://a/x?ssid=1"],
            "judged_irrelevant_urls": ["https://amazon.in/dp/B1/ref=sr_1_3"],
        })
        self.assertEqual(judged, {"https://a/x", "https://amazon.in/dp/B1"})


class TestSplitMetrics(unittest.TestCase):
    def test_metrics_are_counted_per_split(self):
        rows = [_row(1, "catalog", hit1=1.0), _row(2, "catalog"),
                _row(11, "realworld")]
        by_split = split_metrics(rows)
        self.assertEqual(by_split["catalog"]["query_mix"]["total"], 2)
        self.assertEqual(by_split["realworld"]["query_mix"]["total"], 1)
        self.assertEqual(by_split["catalog"]["verified"]["hit@1"], 0.5)
        self.assertEqual(by_split["realworld"]["verified"]["hit@1"], 0.0)


class TestSignTest(unittest.TestCase):
    def test_values(self):
        self.assertEqual(sign_test_p(5, 0), 0.0625)
        self.assertEqual(sign_test_p(0, 5), 0.0625)
        self.assertEqual(sign_test_p(1, 1), 1.0)
        self.assertEqual(sign_test_p(0, 0), 1.0)


class TestPairedComparison(unittest.TestCase):
    def setUp(self):
        self.ladder = [
            _row(1, hit1=0.0, mrr=0.2),                    # agent wins
            _row(2, hit1=1.0, mrr=1.0),                    # ladder wins
            _row(3, hit1=1.0, mrr=1.0),                    # tie
            _row(4, hit1=1.0, mrr=1.0, labelled=False),    # unlabelled: dropped
            _row(5, hit1=1.0, mrr=1.0),                    # no agent row: dropped
        ]
        self.agent = [
            _row(1, hit1=1.0, mrr=1.0, strategy="agent", top1_judged=False,
                 replay_misses=2),
            _row(2, hit1=0.0, mrr=0.5, strategy="agent->ladder-fallback"),
            _row(3, hit1=1.0, mrr=1.0, strategy="agent"),
            _row(4, hit1=1.0, mrr=1.0, strategy="agent", labelled=False),
        ]

    def test_pairs_only_queries_labelled_in_both_arms(self):
        per_query, summary = paired_comparison(self.ladder, self.agent)
        self.assertEqual([p["query_id"] for p in per_query], [1, 2, 3])
        self.assertEqual(summary["n_paired"], 3)

    def test_outcomes_and_tallies(self):
        per_query, summary = paired_comparison(self.ladder, self.agent)
        self.assertEqual([p["hit@1_outcome"] for p in per_query],
                         ["agent", "ladder", "tie"])
        self.assertEqual([p["mrr_outcome"] for p in per_query],
                         ["agent", "ladder", "tie"])
        h = summary["hit@1"]
        self.assertEqual((h["agent_wins"], h["ladder_wins"], h["ties"]), (1, 1, 1))
        self.assertEqual(h["mean_diff"], 0.0)
        self.assertEqual(h["sign_test_p"], 1.0)
        self.assertEqual(summary["mrr"]["mean_diff"], round((0.8 - 0.5) / 3, 3))

    def test_fallback_replay_misses_and_unjudged_are_counted(self):
        per_query, summary = paired_comparison(self.ladder, self.agent)
        self.assertEqual(summary["agent_fell_back"], 1)
        self.assertTrue(per_query[1]["agent"]["fell_back"])
        self.assertEqual(summary["replay_misses"], {"ladder": 0, "agent": 2})
        self.assertEqual(summary["unjudged_top1"], {"ladder": 0, "agent": 1})


if __name__ == "__main__":
    unittest.main()
