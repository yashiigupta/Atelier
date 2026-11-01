"""
Tests for app/core/decision_trace.py and the trace lines the worker and the
agent write.

Two contracts: the trace is an observer that can never break a search (a failed
write returns False, it does not raise), and it really does record every
decision — one ladder_round per ladder round, one agent_tool_call per tool the
agent called.

No network and no real LLM: run_round and the model client are stubbed.
"""

import asyncio
import json
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from app.core.decision_trace import DecisionTrace
from app.core.vlm_breaker import reset_vlm_breaker
from app.planner import agent as agent_mod
from app.planner.worker import RetrievalWorker, RoundOutcome
from app.schemas.fashion import ClothingItem, FARSSubScores, Product, ProductMatch


def _read(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def _match(score):
    return ProductMatch(
        product=Product(title="Brown Top", brand="B", price=499.0, url="https://m/1",
                        image_url="https://i/1.jpg", marketplace="Myntra"),
        fars_score=score,
        sub_scores=FARSSubScores(visual=score, color=1.0, fabric=0.5, pattern=0.5,
                                 fit=0.5, price=1.0, availability=1.0, total=score),
        explanation="",
    )


class _TraceTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="fsa-trace-test-")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        env = mock.patch.dict(os.environ, {"FSA_TRACE": "1", "FSA_TRACE_DIR": self.dir,
                                           "FSA_REPLAY": "off"})
        env.start()
        self.addCleanup(env.stop)


class TestDecisionTrace(_TraceTest):
    def test_one_write_is_one_json_line(self):
        tr = DecisionTrace(7)
        self.assertTrue(tr.write("search_start", query="brown top"))
        self.assertTrue(os.path.basename(tr.path).endswith("-item7.jsonl"))
        [rec] = _read(tr.path)
        self.assertEqual((rec["event"], rec["query"]), ("search_start", "brown top"))
        self.assertIn("ts", rec)
        self.assertIn("t_s", rec)

    def test_disabled_writes_nothing(self):
        os.environ["FSA_TRACE"] = "0"
        tr = DecisionTrace(1)
        self.assertIsNone(tr.path)
        self.assertFalse(tr.write("search_start"))
        self.assertEqual(os.listdir(self.dir), [])

    def test_unwritable_directory_returns_false_without_raising(self):
        not_a_dir = os.path.join(self.dir, "a-file")
        open(not_a_dir, "w").close()
        tr = DecisionTrace(1, directory=not_a_dir)
        self.assertFalse(tr.write("search_start"))
        self.assertIsNone(tr.path, "a failed trace turns itself off")
        self.assertFalse(tr.write("search_end"))

    def test_unserialisable_field_is_still_written(self):
        tr = DecisionTrace(1)
        self.assertTrue(tr.write("odd", thing=object()))
        self.assertIn("object", _read(tr.path)[0]["thing"])


def _worker(**kw):
    return RetrievalWorker(item_id=1, crop_bytes=None,
                           query_item=ClothingItem(id=1, category="Top", color="Brown"),
                           **kw)


class TestLadderTrace(_TraceTest):
    def test_ladder_execute_writes_start_plan_rounds_end(self):
        w = _worker()
        rounds = []

        async def run_round(query, marketplaces=None, include_index_candidates=False):
            rounds.append(query)
            return RoundOutcome(query=query, raw_candidates=3)
        w.run_round = run_round

        asyncio.run(w.execute())

        events = [r["event"] for r in _read(w.decision_trace.path)]
        self.assertGreater(len(rounds), 0)
        self.assertEqual(events, ["search_start", "ladder_plan"]
                         + ["ladder_round"] * len(rounds) + ["search_end"])
        lines = _read(w.decision_trace.path)
        self.assertEqual(lines[2]["observation"]["candidates_returned"], 3)
        self.assertEqual(lines[-1]["replay_misses"], 0)


def _tool_call(cid, name, args):
    return SimpleNamespace(id=cid, function=SimpleNamespace(name=name,
                                                            arguments=json.dumps(args)))


class _FakeClient:
    """Replays one scripted list of tool calls per model turn."""

    def __init__(self, turns):
        self._turns = list(turns)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        msg = SimpleNamespace(content="", tool_calls=self._turns.pop(0))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class TestAgentTrace(_TraceTest):
    def test_every_tool_call_is_one_trace_line(self):
        reset_vlm_breaker()
        self.addCleanup(reset_vlm_breaker)
        w = _worker()

        async def run_round(query, marketplaces=None, include_index_candidates=False):
            w.best_overall = _match(0.5)     # below the 0.9 target, so no early stop
            return RoundOutcome(query=query, scored=4)
        w.run_round = run_round

        client = _FakeClient([
            [_tool_call("c1", "search_marketplaces", {"query": "q1", "rationale": "r"})],
            [_tool_call("c2", "search_marketplaces", {"query": "q2", "rationale": "r"})],
            [_tool_call("c3", "finish", {"reason": "good enough"})],
        ])
        with mock.patch.object(agent_mod, "get_openai_client", lambda: client), \
             mock.patch.object(agent_mod, "get_vlm_model", lambda: "test-model"):
            asyncio.run(agent_mod.RetrievalAgent(w).run())

        lines = _read(w.decision_trace.path)
        calls = [r for r in lines if r["event"] == "agent_tool_call"]
        self.assertEqual([c["tool"] for c in calls],
                         ["search_marketplaces", "search_marketplaces", "finish"])
        self.assertEqual(calls[0]["args"]["query"], "q1")
        self.assertEqual(calls[0]["result"]["query"], "q1")
        self.assertEqual(lines[-1]["event"], "agent_end")
        self.assertEqual((lines[-1]["search_calls"], lines[-1]["best_pct"]), (2, 50))


if __name__ == "__main__":
    unittest.main()
