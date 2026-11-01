"""
Tests for the optional `stage` field on worker progress events.

The UI's step tracker moves on `stage` ("search" / "rank" / "verify") instead of
pattern-matching message text, so it must be sent when given and left out
otherwise (older events keep their exact shape).
"""

import asyncio
import unittest

from app.planner.worker import RetrievalWorker
from app.schemas.fashion import ClothingItem


def _worker(events):
    return RetrievalWorker(item_id=1, crop_bytes=None,
                           query_item=ClothingItem(id=1, category="Top", color="Brown"),
                           event_callback=events.append)


class _NoResults:
    async def search(self, query, category, color):
        return []


class TestWorkerStage(unittest.TestCase):
    def test_stage_sent_only_when_given(self):
        events = []
        w = _worker(events)
        w.log("Visually ranking 5 candidates...", stage="rank")
        w.log("Category gate dropped 2 off-category candidates.")
        self.assertEqual(events[0]["stage"], "rank")
        self.assertNotIn("stage", events[1])

    def test_each_round_starts_with_search_stage(self):
        events = []
        w = _worker(events)
        w.scrapers = {"Myntra": _NoResults()}
        asyncio.run(w.gather_candidates("brown top"))
        self.assertEqual(events[0]["stage"], "search")


if __name__ == "__main__":
    unittest.main()
