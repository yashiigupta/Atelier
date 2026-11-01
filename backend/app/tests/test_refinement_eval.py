"""
Tests for the refinement-chat accuracy benchmark (benchmark/refinement_eval.py).

They pin the grading vocabulary (what counts as a pass), that the 30-case file
is well formed and that a rules-only run over every case completes. They do NOT pin the baseline pass rate, and write no results files.
"""

import asyncio
import os
import sys
import unittest

# benchmark/ lives at the repo root, but tests run with backend/ on sys.path.
_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from app.planner import assistant as A  # noqa: E402
from benchmark.refinement_eval import (  # noqa: E402
    build_request, check, load_cases, run_cases, summarise,
)

# One hand-built output in run_assistant's shape: a rerun of the dupatta.
OUT = {"reply": "#1 scores 86%, mostly from visual and colour.",
       "source": "llm",
       "memory": {"max_price": 900.0, "min_price": None, "marketplaces": ["Myntra", "Ajio"],
                  "notes": "festive embroidered", "count": None},
       "action": {"type": "rerun", "item_ids": [2], "items": [{"id": 2, "color": "Mustard Yellow"}],
                  "budget_text": "under ₹900", "count": None}}
FILTER_OUT = {**OUT, "action": {"type": "filter", "keep": {"1": [1], "2": []}}}


class TestCheck(unittest.TestCase):
    def test_action_str_or_list(self):
        self.assertIsNone(check(OUT, "action", "rerun"))
        self.assertIsNone(check(OUT, "action", ["filter", "rerun"]))
        self.assertEqual(check(OUT, "action", "filter"), "action: want filter, got rerun")

    def test_memory_fields(self):
        self.assertIsNone(check(OUT, "memory.max_price", 900))          # 900 == 900.0
        self.assertIsNotNone(check(OUT, "memory.max_price", 1000))
        self.assertIsNone(check(OUT, "memory.min_price", None))
        self.assertIsNotNone(check(OUT, "memory.max_price", None))
        self.assertIsNone(check(OUT, "memory.marketplaces", ["ajio", "MYNTRA"]))  # order, case
        self.assertIsNotNone(check(OUT, "memory.marketplaces", ["Myntra"]))
        self.assertIsNone(check(OUT, "memory.notes", "Festive"))        # substring
        self.assertIsNotNone(check(OUT, "memory.count", 3))

    def test_rerun_item_ids_fail_on_a_filter(self):
        self.assertIsNone(check(OUT, "rerun.item_ids", [2]))
        self.assertEqual(check(FILTER_OUT, "rerun.item_ids", [2]),
                         "rerun.item_ids: want [2], got filter action")

    def test_rerun_item_fields(self):
        self.assertIsNone(check(OUT, "rerun.items[2].color", "mustard"))
        self.assertIsNotNone(check(OUT, "rerun.items[2].fabric", "silk"))  # field not sent
        self.assertIsNotNone(check(OUT, "rerun.items[1].color", "mustard"))  # piece not re-run
        self.assertIsNotNone(check(FILTER_OUT, "rerun.items[2].color", "mustard"))

    def test_filter_keep(self):
        self.assertIsNone(check(FILTER_OUT, "filter.keep", {"2": [], "1": [1]}))
        self.assertIsNone(check({**OUT, "action": {"type": "filter", "keep": {"1": [3, 1]}}},
                                "filter.keep", {1: [1, 3]}))         # key type, rank order
        self.assertIsNotNone(check(FILTER_OUT, "filter.keep", {"1": [1, 2], "2": []}))
        self.assertEqual(check(OUT, "filter.keep", {"1": [1]}),
                         "filter.keep: want {'1': [1]}, got rerun action")

    def test_reply_contains_any(self):
        self.assertIsNone(check(OUT, "reply_contains_any", ["budget", "COLOUR"]))
        self.assertIsNotNone(check(OUT, "reply_contains_any", ["chiffon"]))
        with self.assertRaises(ValueError):
            check(OUT, "reply_contains_any", "colour")

    def test_unknown_key_raises(self):
        with self.assertRaises(ValueError):
            check(OUT, "rerun.colour", "blue")


class TestCasesFile(unittest.TestCase):
    def setUp(self):
        self.fixture, self.cases = load_cases()

    def test_thirty_unique_ids(self):
        ids = [c["id"] for c in self.cases]
        self.assertEqual((len(ids), len(set(ids))), (30, 30))

    def test_every_case_builds_and_grades_with_rules(self):
        for case in self.cases:  # build_request raises if a case isn't a valid request
            self.assertIsInstance(build_request(self.fixture, case), A.AssistantRequest)
        rows = asyncio.run(run_cases(self.fixture, self.cases, rules=True))  # grades every case
        self.assertEqual(len(rows), 30)
        self.assertEqual({r["source"] for r in rows}, {"rules"})
        self.assertTrue(0 <= summarise(rows)["pass_rate"] <= 1)


class TestSummarise(unittest.TestCase):
    def test_counts_by_source_and_tag(self):
        rows = [{"source": "llm", "tag": "budget", "passed": True},
                {"source": "llm", "tag": "colour", "passed": False},
                {"source": "rules", "tag": "budget", "passed": True}]
        s = summarise(rows)
        self.assertEqual((s["total"], s["passed"], s["pass_rate"]), (3, 2, 0.667))
        self.assertEqual(s["by_source"], {"llm": {"n": 2, "passed": 1}, "rules": {"n": 1, "passed": 1}})
        self.assertEqual(s["by_tag"]["budget"], {"n": 2, "passed": 2})


if __name__ == "__main__":
    unittest.main()
