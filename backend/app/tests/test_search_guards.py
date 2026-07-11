"""
Tests for the four guards added after the agent shipped past existing protections.

Each pins a regression that was real, not hypothetical:

1. Cancellation stopped at the worker boundary, so a closed browser tab left an
   agent making billable LLM calls and scraper requests to completion — a
   regression against the disconnect handling it should have inherited.
2. /api/search/stream had no auth and no rate limit while the CHEAPER admin
   endpoints were gated. With the agent selectable from the UI that inversion let
   one anonymous caller trigger ~45 LLM calls per request.
3. The agent's wall-clock cap was a fixed 100s under a 120s whole-search cap, so
   a multi-garment agent search was nearly always truncated by the outer deadline.
4. Falling back from a partial agent run re-ran the ladder from scratch, repeating
   scraper calls the agent had already made.
"""

import asyncio
import json
import os
import unittest
from types import SimpleNamespace
from unittest import mock

from fastapi import HTTPException

from app.core import security
from app.planner import agent as agent_mod
from app.planner.worker import RetrievalWorker, RoundOutcome
from app.schemas.fashion import ClothingItem, FARSSubScores, Product, ProductMatch


def _run(coro):
    return asyncio.run(coro)


def _match(score=0.7):
    return ProductMatch(
        product=Product(title="t", brand="b", price=499.0, url="https://m/1",
                        image_url="https://i/1.jpg", marketplace="Myntra"),
        fars_score=score,
        sub_scores=FARSSubScores(visual=score, color=1.0, fabric=0.5, pattern=0.5,
                                 fit=0.5, price=1.0, availability=1.0, total=score),
        explanation="")


def _worker(**kw):
    return RetrievalWorker(
        item_id=1,
        query_item=ClothingItem(id=1, category="Kurta Set", color="Blue",
                                fabric="Cotton", pattern="Printed", fit="Anarkali",
                                gender="Women", confidence=1.0),
        crop_bytes=kw.pop("crop_bytes", b"x"),
        confidence_threshold=kw.pop("confidence_threshold", 0.99),
        **kw)


def _tool_call(cid, name, args):
    return SimpleNamespace(id=cid, type="function",
                           function=SimpleNamespace(name=name,
                                                    arguments=json.dumps(args)))


class _FakeClient:
    def __init__(self, turns):
        self._turns = list(turns)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kw):
        self.calls += 1
        turn = self._turns.pop(0) if self._turns else []
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="", tool_calls=turn or None))])


# --------------------------------------------------------------------------- #
# 1. Cancellation reaches the agent loop
# --------------------------------------------------------------------------- #

class TestCancellationReachesTheAgent(unittest.TestCase):
    def setUp(self):
        self.rounds = []

    def _stub(self, w, best=None):
        async def run_round(query, marketplaces=None, include_index_candidates=False):
            self.rounds.append(query)
            if best is not None:
                w.best_overall = best
            return RoundOutcome(query=query, scored=5)
        w.run_round = run_round

    def test_worker_exposes_cancellation(self):
        w = _worker(is_cancelled=lambda: True)
        self.assertTrue(w.cancelled())
        self.assertFalse(_worker(is_cancelled=lambda: False).cancelled())
        self.assertFalse(_worker().cancelled(), "no callback means not cancelled")

    def test_broken_callback_cannot_break_a_search(self):
        def boom():
            raise RuntimeError("request object went away")
        self.assertFalse(_worker(is_cancelled=boom).cancelled())

    def test_agent_stops_making_llm_calls_once_the_client_is_gone(self):
        # The regression: an agent kept spending per-step LLM calls after the tab
        # closed, because cancellation was only checked before execute().
        gone = {"v": False}
        w = _worker(is_cancelled=lambda: gone["v"])
        self._stub(w, best=_match())
        turns = [[_tool_call(f"c{i}", "search_marketplaces",
                             {"query": f"q{i}", "rationale": "r"})] for i in range(8)]
        client = _FakeClient(turns)
        with mock.patch.object(agent_mod, "get_openai_client", lambda: client), \
             mock.patch.object(agent_mod, "get_vlm_model", lambda: "m"):
            a = agent_mod.RetrievalAgent(w, max_steps=8, max_search_calls=8)
            # Disconnect after the first search executes.
            original = w.run_round

            async def run_and_disconnect(query, **kw):
                out = await original(query, **kw)
                gone["v"] = True
                return out
            w.run_round = run_and_disconnect
            _run(a.run())

        self.assertEqual(len(self.rounds), 1, "no retrieval after disconnect")
        self.assertLessEqual(client.calls, 2, f"stopped spending LLM calls (made {client.calls})")

    def test_run_round_bails_immediately_when_cancelled(self):
        w = _worker(is_cancelled=lambda: True)
        outcome = _run(w.run_round("anything"))
        self.assertTrue(outcome.cancelled)
        self.assertEqual(outcome.raw_candidates, 0)

    def test_ladder_stops_between_rounds_when_cancelled(self):
        w = _worker(is_cancelled=lambda: True)
        self._stub(w)
        _run(w.run_ladder())
        self.assertEqual(self.rounds, [])


# --------------------------------------------------------------------------- #
# 2. Rate limiting and concurrency
# --------------------------------------------------------------------------- #

class _Req:
    def __init__(self, host="203.0.113.9"):
        self.client = SimpleNamespace(host=host) if host else None
        self.headers = {}


class TestSearchRateLimit(unittest.TestCase):
    def setUp(self):
        security._reset_rate_limits()
        self.addCleanup(security._reset_rate_limits)

    def test_agent_gets_a_tighter_budget_than_the_ladder(self):
        # The agent costs an LLM call per step, so it must not share the ladder's
        # allowance.
        with mock.patch.dict(os.environ, {"FSA_RATE_LIMIT_LADDER": "10",
                                          "FSA_RATE_LIMIT_AGENT": "2"}):
            for _ in range(2):
                security.check_search_rate(_Req(), "agent")
            with self.assertRaises(HTTPException) as ctx:
                security.check_search_rate(_Req(), "agent")
            self.assertEqual(ctx.exception.status_code, 429)
            # The ladder budget is separate and still available.
            security.check_search_rate(_Req(), "ladder")

    def test_limit_is_per_client(self):
        with mock.patch.dict(os.environ, {"FSA_RATE_LIMIT_AGENT": "1"}):
            security.check_search_rate(_Req("203.0.113.1"), "agent")
            with self.assertRaises(HTTPException):
                security.check_search_rate(_Req("203.0.113.1"), "agent")
            security.check_search_rate(_Req("203.0.113.2"), "agent")  # different client

    def test_loopback_is_exempt(self):
        # Local dev and the benchmark runner both hammer this endpoint;
        # throttling them protects nothing and breaks the tooling.
        with mock.patch.dict(os.environ, {"FSA_RATE_LIMIT_AGENT": "1"}):
            for _ in range(20):
                security.check_search_rate(_Req("127.0.0.1"), "agent")

    def test_429_carries_retry_after(self):
        with mock.patch.dict(os.environ, {"FSA_RATE_LIMIT_AGENT": "1"}):
            security.check_search_rate(_Req(), "agent")
            with self.assertRaises(HTTPException) as ctx:
                security.check_search_rate(_Req(), "agent")
        self.assertIn("Retry-After", ctx.exception.headers or {})

    def test_unknown_strategy_uses_the_ladder_budget(self):
        with mock.patch.dict(os.environ, {"FSA_RATE_LIMIT_LADDER": "1"}):
            security.check_search_rate(_Req(), None)
            with self.assertRaises(HTTPException):
                security.check_search_rate(_Req(), None)


class TestSearchConcurrency(unittest.TestCase):
    def setUp(self):
        security._reset_rate_limits()
        self.addCleanup(security._reset_rate_limits)

    def test_concurrency_is_capped_and_released(self):
        with mock.patch.dict(os.environ, {"FSA_MAX_CONCURRENT_SEARCHES": "2"}):
            security.acquire_search_slot()
            security.acquire_search_slot()
            self.assertEqual(security.in_flight_searches(), 2)
            with self.assertRaises(HTTPException) as ctx:
                security.acquire_search_slot()
            self.assertEqual(ctx.exception.status_code, 503)
            security.release_search_slot()
            security.acquire_search_slot()   # slot freed
        security.release_search_slot()
        security.release_search_slot()

    def test_release_never_goes_negative(self):
        for _ in range(3):
            security.release_search_slot()
        self.assertEqual(security.in_flight_searches(), 0)

    def test_endpoint_acquires_before_streaming(self):
        # Raising inside the stream generator cannot produce a 503 — the response
        # has already committed — so the slot must be taken in the handler body.
        import inspect
        from app.api import search as search_api
        src = inspect.getsource(search_api.stream_search)
        acquire_at = src.index("acquire_search_slot()")
        gen_at = src.index("async def event_generator")
        self.assertLess(acquire_at, gen_at,
                        "the slot must be acquired before the generator is defined")


# --------------------------------------------------------------------------- #
# 3. Deadline composition
# --------------------------------------------------------------------------- #

class TestDeadlineComposition(unittest.TestCase):
    def test_agent_budget_is_derived_from_the_search_deadline(self):
        from app.planner.planner import RETRIEVAL_BUDGET_FRACTION
        self.assertLess(RETRIEVAL_BUDGET_FRACTION, 1.0,
                        "headroom must remain for explanations and selection")
        self.assertGreater(RETRIEVAL_BUDGET_FRACTION, 0.5,
                           "retrieval is the bulk of the work")

    def test_worker_accepts_and_forwards_a_retrieval_budget(self):
        w = _worker(retrieval_budget_s=42.0, search_strategy="agent")
        self.assertEqual(w.retrieval_budget_s, 42.0)
        captured = {}

        class _Agent:
            def __init__(self, worker, deadline_s=None, **kw):
                captured["deadline_s"] = deadline_s

            async def run(self):
                return None

        with mock.patch.object(agent_mod, "RetrievalAgent", _Agent):
            _run(w.run_agent())
        self.assertEqual(captured["deadline_s"], 42.0)

    def test_falls_back_to_the_module_default_without_a_budget(self):
        w = _worker(search_strategy="agent")
        captured = {}

        class _Agent:
            def __init__(self, worker, deadline_s=None, **kw):
                captured["deadline_s"] = deadline_s

            async def run(self):
                return None

        with mock.patch.object(agent_mod, "RetrievalAgent", _Agent):
            _run(w.run_agent())
        self.assertEqual(captured["deadline_s"], agent_mod.AGENT_DEADLINE_S)


# --------------------------------------------------------------------------- #
# 4. Fallback does not repeat searches
# --------------------------------------------------------------------------- #

class TestFallbackDoesNotRepeatWork(unittest.TestCase):
    def setUp(self):
        self.rounds = []

    def _stub_gather(self, w):
        """Let run_round execute for real but stub the I/O away.

        gather_index_candidates is stubbed too: the catalog index now exists on
        disk, and touching it loads the embedding model — which took the whole
        suite from 0.6s to 9.8s. Unit tests should not pay for a model load."""
        async def gather(query, marketplaces=None):
            self.rounds.append(query)
            return []

        async def no_index():
            return []
        w.gather_candidates = gather
        w.gather_index_candidates = no_index

    def test_a_search_is_recorded_once_performed(self):
        w = _worker()
        self._stub_gather(w)
        self.assertFalse(w.already_searched("blue kurta set"))
        _run(w.run_round("blue kurta set"))
        self.assertTrue(w.already_searched("blue kurta set"))

    def test_search_identity_normalizes_whitespace_and_case(self):
        w = _worker()
        self._stub_gather(w)
        _run(w.run_round("Blue  Kurta   Set"))
        self.assertTrue(w.already_searched("blue kurta set"))

    def test_marketplace_subset_is_part_of_the_identity(self):
        # Same words on different sites is a genuinely different search.
        w = _worker()
        self._stub_gather(w)
        _run(w.run_round("blue kurta set", marketplaces=["Myntra"]))
        self.assertTrue(w.already_searched("blue kurta set", ["Myntra"]))
        self.assertFalse(w.already_searched("blue kurta set", ["Amazon"]))
        self.assertFalse(w.already_searched("blue kurta set"))

    def test_ladder_skips_queries_the_agent_already_ran(self):
        w = _worker()
        self._stub_gather(w)
        variants = w.build_query_variants()
        self.assertGreater(len(variants), 1, "sanity: the ladder should have variants")
        # Simulate the agent having already tried the ladder's first two queries.
        _run(w.run_round(variants[0]))
        _run(w.run_round(variants[1]))
        before = len(self.rounds)

        _run(w.run_ladder())
        newly_searched = self.rounds[before:]
        self.assertNotIn(variants[0], newly_searched)
        self.assertNotIn(variants[1], newly_searched)
        self.assertEqual(len(set(self.rounds)), len(self.rounds),
                         "no query should be scraped twice across agent + fallback")


if __name__ == "__main__":
    unittest.main()
