"""
Tests for the search wall-clock deadline and client-disconnect cancellation.

Nothing bounded a search before this: each worker could run up to nine query
rounds x six marketplaces x ~120 image downloads plus VLM calls, with only
per-request timeouts and no total cap (observed mean 129.9s against a documented
10s target). And /api/search/stream never checked for disconnect, so closing the
browser tab left all of that running to completion for nobody.

The planner is exercised with stub workers so these run in milliseconds and
touch no network.
"""

import asyncio
import unittest
from unittest import mock

from app.planner.planner import RetrievalPlanner
from app.schemas.fashion import ClothingItem, OutfitAnalysis


def _items(n=2):
    return [ClothingItem(id=i + 1, category="Kurti", color="Blue", confidence=1.0)
            for i in range(n)]


class _StubWorker:
    """Stands in for RetrievalWorker: sleeps for `delay`, then reports nothing."""

    instances = []

    def __init__(self, *args, **kwargs):
        self.item_id = kwargs.get("item_id", 0)
        self.query_item = kwargs["query_item"]
        self.crop_bytes = kwargs.get("crop_bytes")
        self.top_results = []
        self.ranked_matches = []
        self.executed = False
        self.cancelled = False
        # The planner sums these into the finished event's verify_cost block. A
        # double that omits them would make the planner raise here in production
        # too, so they belong on the double rather than being papered over with a
        # getattr default — a cost metric that silently reads 0 when the counter
        # is missing is worse than an AttributeError.
        self.verify_api_calls = 0
        self.verify_cache_hits = 0
        self.verify_cache_misses = 0
        self.verify_skipped_breaker = 0
        _StubWorker.instances.append(self)

    async def execute(self):
        self.executed = True
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return None

    delay = 0.01


async def _drain(queue, task):
    """Collect every event the planner emits."""
    events = []
    while not task.done() or not queue.empty():
        try:
            events.append(await asyncio.wait_for(queue.get(), timeout=0.05))
        except asyncio.TimeoutError:
            continue
    await task
    return events


class _PlannerHarness(unittest.TestCase):
    def setUp(self):
        _StubWorker.instances = []
        _StubWorker.delay = 0.01
        self.planner = RetrievalPlanner(confidence_threshold=0.90)
        # No image => no VLM, no segmentation, no PIL work.
        self.patches = [
            mock.patch("app.planner.planner.RetrievalWorker", _StubWorker),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def _run(self, **kwargs):
        async def go():
            q = asyncio.Queue()
            task = asyncio.create_task(
                self.planner.execute_search(None, q, items=_items(), **kwargs))
            return await _drain(q, task)
        return asyncio.run(go())

    @staticmethod
    def _final(events):
        finals = [e for e in events if e["event"] == "finished"]
        assert finals, "planner never emitted a 'finished' event"
        return finals[-1]["data"]


class TestDeadline(_PlannerHarness):
    def test_fast_search_completes_and_is_not_marked_partial(self):
        data = self._final(self._run(deadline_s=5.0))
        self.assertFalse(data["partial"])
        self.assertIn("successfully", data["message"])
        self.assertTrue(all(w.executed for w in _StubWorker.instances))

    def test_slow_search_is_cut_off_at_the_deadline(self):
        _StubWorker.delay = 30.0     # would hang far past the deadline
        events = self._run(deadline_s=0.15)
        data = self._final(events)
        self.assertTrue(data["partial"], "a timed-out search must be flagged partial")
        self.assertIn("time limit", data["message"])
        # And the in-flight work is actually cancelled, not merely abandoned.
        self.assertTrue(any(w.cancelled for w in _StubWorker.instances))

    def test_timeout_still_reports_one_entry_per_requested_item(self):
        # A partial result must not silently drop items from the response shape.
        _StubWorker.delay = 30.0
        data = self._final(self._run(deadline_s=0.15))
        self.assertEqual(set(data["matches"].keys()), {"1", "2"})

    def test_timeout_emits_a_user_visible_notice(self):
        _StubWorker.delay = 30.0
        events = self._run(deadline_s=0.15)
        msgs = [e["data"].get("message", "") for e in events
                if e["event"] == "worker_update"]
        self.assertTrue(any("time limit" in m for m in msgs),
                        "the user should be told the search was truncated")

    def test_no_deadline_means_no_cap(self):
        data = self._final(self._run(deadline_s=None))
        self.assertFalse(data["partial"])


class TestDisconnectCancellation(_PlannerHarness):
    def test_workers_are_skipped_once_the_client_is_gone(self):
        data = self._final(self._run(deadline_s=5.0, is_cancelled=lambda: True))
        # No worker should have started any scraping.
        self.assertTrue(all(not w.executed for w in _StubWorker.instances))
        self.assertEqual(set(data["matches"].keys()), {"1", "2"})

    def test_workers_run_normally_when_the_client_is_present(self):
        self._run(deadline_s=5.0, is_cancelled=lambda: False)
        self.assertTrue(all(w.executed for w in _StubWorker.instances))

    def test_a_raising_is_cancelled_callback_does_not_break_the_search(self):
        # Defensive: the callback reaches into request state, so it must never be
        # able to take the whole search down.
        def boom():
            raise RuntimeError("request object went away")
        data = self._final(self._run(deadline_s=5.0, is_cancelled=boom))
        self.assertFalse(data["partial"])
        self.assertTrue(all(w.executed for w in _StubWorker.instances))


class TestDeadlineConfig(unittest.TestCase):
    def test_endpoint_deadline_is_read_from_env_with_a_floor(self):
        import os
        from app.api.search import _deadline, DEFAULT_DEADLINE_S
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FSA_SEARCH_DEADLINE_S", None)
            self.assertEqual(_deadline(), DEFAULT_DEADLINE_S)
        with mock.patch.dict(os.environ, {"FSA_SEARCH_DEADLINE_S": "45"}):
            self.assertEqual(_deadline(), 45.0)
        # A floor so a typo can't make every search fail instantly.
        with mock.patch.dict(os.environ, {"FSA_SEARCH_DEADLINE_S": "0.5"}):
            self.assertEqual(_deadline(), 10.0)
        with mock.patch.dict(os.environ, {"FSA_SEARCH_DEADLINE_S": "not-a-number"}):
            self.assertEqual(_deadline(), DEFAULT_DEADLINE_S)


class TestDecompositionRouting(_PlannerHarness):
    """The three ways a request can arrive, one of which used to 500.

    /api/search/stream accepts an image, a free-text hint, or a pre-decomposed
    items list. The text-only case had NO branch: the planner called
    analyze_image(None), which crashed on Image.open(BytesIO(None)). The UI hid it
    by calling /api/vision/decompose_text first and sending `items`, so anyone
    driving the documented endpoint directly — including from /docs — got a 500.
    """

    def _run_with(self, **kwargs):
        async def go():
            q = asyncio.Queue()
            task = asyncio.create_task(
                self.planner.execute_search(event_queue=q, deadline_s=5.0, **kwargs))
            return await _drain(q, task)
        return asyncio.run(go())

    def test_text_only_request_decomposes_the_text(self):
        called = {}

        async def fake_decompose_text(text):
            called["text"] = text
            return OutfitAnalysis(items=_items(1))

        with mock.patch.object(self.planner.vision_tool, "decompose_text",
                               fake_decompose_text), \
             mock.patch.object(self.planner.vision_tool, "analyze_image",
                               mock.AsyncMock()) as analyze:
            events = self._run_with(file_bytes=None, hint="women brown ruffle top")
        self.assertEqual(called.get("text"), "women brown ruffle top")
        analyze.assert_not_called()
        self.assertTrue(any(e["event"] == "finished" for e in events))

    def test_image_request_still_uses_image_analysis(self):
        async def fake_analyze(file_bytes, hint=None):
            return OutfitAnalysis(items=_items(1))

        with mock.patch.object(self.planner.vision_tool, "analyze_image", fake_analyze), \
             mock.patch.object(self.planner.vision_tool, "decompose_text",
                               mock.AsyncMock()) as dt, \
             mock.patch("app.planner.planner.OutfitSegmentation") as seg:
            seg.return_value.parse = mock.AsyncMock(return_value=False)
            self._run_with(file_bytes=b"not-a-real-image", hint=None)
        dt.assert_not_called()

    def test_empty_request_errors_cleanly_instead_of_crashing(self):
        events = self._run_with(file_bytes=None, hint=None)
        errors = [e for e in events if e["event"] == "error"]
        self.assertTrue(errors, "an empty request should surface an error event")
        self.assertIn("image", errors[0]["data"]["message"].lower())
        # And it must still terminate the stream properly.
        self.assertTrue(any(e["event"] == "finished" for e in events))

    def test_decomposition_finding_nothing_ends_cleanly(self):
        async def empty(text):
            return OutfitAnalysis(items=[])

        with mock.patch.object(self.planner.vision_tool, "decompose_text", empty):
            events = self._run_with(file_bytes=None, hint="zzzz qqqq")
        msgs = [e["data"].get("message", "") for e in events]
        self.assertTrue(any("couldn't identify" in m for m in msgs))
        self.assertTrue(any(e["event"] == "finished" for e in events))


if __name__ == "__main__":
    unittest.main()
