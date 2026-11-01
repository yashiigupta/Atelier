"""
Tests for the labelling tool's merge logic (backend/scripts/label_ui.py).

Ground truth is the most expensive data in the project — every label is a human
judgement. These pin down that a second labelling pass can only ADD to it: an
earlier label is never silently deleted, a positive is never overridden by a
later "irrelevant", and Amazon's per-position `/ref=` URLs count as one product.
All offline: no scraping, no model calls.
"""

import json
import os
import sys
import tempfile
import unittest

# benchmark/ lives at the repo root, but tests run with backend/ on sys.path.
_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from scripts.label_ui import apply_labels, merge_labels  # noqa: E402

A = "https://www.flipkart.com/a/p/itm1"
B = "https://www.myntra.com/b/2"
C = "https://www.ajio.com/c/p/3"
AMZ = "https://www.amazon.in/Black-Dress/dp/B074SZDDLZ"


def _query(**labels):
    return {"query_id": 1, "category": "Dress", "color": "Black", **labels}


class TestMergeLabels(unittest.TestCase):

    def test_second_pass_keeps_old_labels(self):
        q = _query(known_product_urls=[A], related_product_urls=[B],
                   judged_irrelevant_urls=[C])
        new = "https://www.myntra.com/new/9"
        merged = merge_labels(q, {"related_product_urls": [new]})
        self.assertEqual(merged["known_product_urls"], [A])
        self.assertEqual(merged["related_product_urls"], [B, new])  # old first
        self.assertEqual(merged["judged_irrelevant_urls"], [C])

    def test_related_upgrades_to_known(self):
        q = _query(known_product_urls=[], related_product_urls=[A, B])
        merged = merge_labels(q, {"known_product_urls": [A]})
        self.assertEqual(merged["known_product_urls"], [A])
        self.assertEqual(merged["related_product_urls"], [B])

    def test_irrelevant_never_overrides_relevant(self):
        q = _query(known_product_urls=[A], related_product_urls=[B])
        merged = merge_labels(q, {"judged_irrelevant_urls": [A, B, C]})
        self.assertEqual(merged["known_product_urls"], [A])
        self.assertEqual(merged["related_product_urls"], [B])
        self.assertEqual(merged["judged_irrelevant_urls"], [C])

    def test_amazon_ref_variants_dedupe(self):
        q = _query(known_product_urls=[AMZ + "/ref=sr_1_3?keywords=x"])
        merged = merge_labels(q, {"known_product_urls": [AMZ + "/ref=sr_1_19"],
                                  "judged_irrelevant_urls": [AMZ + "/ref=sr_1_7"]})
        self.assertEqual(merged["known_product_urls"], [AMZ])
        self.assertEqual(merged["judged_irrelevant_urls"], [])

    def test_no_entry_leaves_query_unchanged(self):
        q = _query(known_product_urls=[AMZ + "/ref=sr_1_3"])
        self.assertEqual(merge_labels(q, None), q)
        self.assertEqual(merge_labels(q, {}), q)


class TestApplyLabels(unittest.TestCase):

    def test_round_trip_on_temp_queries_file(self):
        queries = [
            _query(known_product_urls=[A], related_product_urls=[]),
            {"query_id": 2, "category": "Kurta", "color": "Red",
             "known_product_urls": [B]},
        ]
        labels = {"1": {"known_product_urls": [],
                        "related_product_urls": [B],
                        "judged_irrelevant_urls": [C]}}
        with tempfile.TemporaryDirectory() as d:
            qpath = os.path.join(d, "queries.json")
            lpath = os.path.join(d, "labels.json")
            with open(qpath, "w") as f:
                json.dump(queries, f)
            with open(lpath, "w") as f:
                json.dump(labels, f)

            apply_labels(lpath, qpath)

            with open(qpath) as f:
                out = json.load(f)
        self.assertEqual(out[0]["known_product_urls"], [A])
        self.assertEqual(out[0]["related_product_urls"], [B])
        self.assertEqual(out[0]["judged_irrelevant_urls"], [C])
        self.assertEqual(out[1], queries[1])  # no entry -> untouched


if __name__ == "__main__":
    unittest.main()
