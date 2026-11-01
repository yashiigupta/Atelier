"""
Tests for the refine-chat shopping assistant (app/planner/assistant.py).

They pin: tools validate input and never half-apply a bad call; explain_match's
points add up to the FARS score; the rule fallback handles the old browser
parser's phrases; the loop is bounded and falls back to rules when the LLM
can't be used; the endpoint has its own rate-limit bucket.

No network and no real LLM: the client is a scripted fake.
"""

import asyncio
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from fastapi import HTTPException
from pydantic import ValidationError

from app.api import assistant as assistant_api
from app.core import security
from app.core.vlm_breaker import reset_vlm_breaker
from app.planner import assistant as A
from app.tools.ranking import fars


def _run(coro):
    return asyncio.run(coro)


def _sub(visual=0.8, color=0.9):
    # Only visual, colour and availability assessable; total as FARS computes it.
    return dict(visual=visual, color=color, fabric=0.5, pattern=0.5, fit=0.5, price=0.5,
                availability=1.0, total=round((0.35 * visual + 0.20 * color + 0.05) / 0.60, 3),
                fabric_assessable=False, pattern_assessable=False,
                fit_assessable=False, price_assessable=False)


def _card(price, market="Myntra", score=None):
    sub = _sub()
    return {"title": f"Top {price}", "brand": "B", "price": price, "marketplace": market,
            "fars_score": sub["total"] if score is None else score,
            "sub_scores": sub, "explanation": "", "label": None}


def _req(message="hi", memory=None, results=None, **extra):
    return A.AssistantRequest.model_validate({
        "message": message,
        "memory": memory or {},
        "items": [{"id": 1, "category": "Top", "color": "Brown"},
                  {"id": 2, "category": "Skirt", "color": "Black"}],
        "results": results if results is not None else {
            "1": [_card(499), _card(1299, "Amazon"), _card(0, "Ajio")],
            "2": [_card(899, "Flipkart")]},
        **extra,
    })


def _state(**kw):
    return A._State(_req(**kw))


# A fake OpenAI-compatible client (extended from test_agent.py): each scripted
# turn is a string (plain-text reply), a list of tool calls, or an Exception.

def _tool_call(cid, name, args):
    return SimpleNamespace(id=cid, type="function",
                           function=SimpleNamespace(name=name, arguments=json.dumps(args)))


class _FakeClient:
    def __init__(self, turns):
        self._turns = list(turns)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs)))  # snapshot messages
        turn = self._turns.pop(0) if self._turns else "Done."
        if isinstance(turn, Exception):
            raise turn
        if isinstance(turn, str):
            msg = SimpleNamespace(content=turn, tool_calls=None)
        else:
            msg = SimpleNamespace(content="", tool_calls=turn)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class TestRequest(unittest.TestCase):
    def test_oversized_message_is_rejected(self):
        with self.assertRaises(ValidationError):
            _req(message="x" * 501)

    def test_results_for_more_pieces_than_items_validate_and_are_ignored(self):
        # Seven searched pieces (string keys) while the chat names only two items.
        req = _req(results={str(i): [_card(499)] for i in range(1, 8)})
        self.assertEqual(list(A._State(req).results), [1, 2])

    def test_card_without_sub_scores_gets_total_only(self):
        card = _card(499)
        del card["sub_scores"]
        r = A.explain_match(_state(results={"1": [card]}), {"item_id": 1, "rank": 1})
        self.assertNotIn("contributions", r)
        self.assertTrue(r["summary"].endswith("%."))

    def test_budget_hint_seeds_empty_memory_only(self):
        self.assertEqual(_state(budget_hint="between 400 and 900").memory.max_price, 900)
        s = _state(budget_hint="under 900", memory={"max_price": 500})
        self.assertEqual(s.memory.max_price, 500)

    def test_long_joined_search_hint_validates_and_seeds(self):
        hint = "red kurta for a wedding, cotton please. " * 7 + "under ₹800. thanks"
        self.assertGreater(len(hint), 290)
        self.assertEqual(_state(budget_hint=hint).memory.max_price, 800)


class TestBudgetText(unittest.TestCase):
    def test_round_trips_through_the_fars_parser(self):
        for lo, hi in [(400, 800), (None, 800), (400, None), (None, 499.5)]:
            pc = fars.parse_price_constraint(
                A.budget_text(A.AssistantMemory(min_price=lo, max_price=hi)))
            self.assertEqual((pc["min"], pc["max"], pc["exclusive_max"]), (lo, hi, False))
        self.assertEqual(A.budget_text(A.AssistantMemory()), "")


class TestFilterResults(unittest.TestCase):
    def test_price_keeps_unknown_prices_and_is_remembered(self):
        s = _state()
        r = A.filter_results(s, {"max_price": 1000})
        self.assertEqual(r, {"kept": {"1": [1, 3], "2": [1]}, "shown": 3})  # #3 price 0
        self.assertEqual(s.memory.max_price, 1000)
        self.assertEqual(s.action, {"type": "filter", "keep": r["kept"]})

    def test_marketplace_is_case_insensitive(self):
        s = _state()
        self.assertEqual(A.filter_results(s, {"marketplaces": ["amazon"]})["kept"],
                         {"1": [2], "2": []})
        self.assertEqual(s.memory.marketplaces, ["Amazon"])

    def test_memory_applies_and_null_or_zero_clears(self):
        s = _state(memory={"max_price": 600, "marketplaces": ["Myntra"]})
        self.assertEqual(A.filter_results(s, {})["kept"]["1"], [1])
        r = A.filter_results(s, {"max_price": 0, "marketplaces": None})
        self.assertEqual(r["kept"]["1"], [1, 2, 3])
        self.assertEqual((s.memory.max_price, s.memory.marketplaces), (None, []))

    def test_bad_input_is_an_error_and_changes_nothing(self):
        for args in ({"marketplaces": ["Etsy"]}, {"max_price": -1},
                     {"min_price": 900, "max_price": 100}):
            s = _state()
            self.assertIn("error", A.filter_results(s, args), args)
            self.assertEqual(s.memory, A.AssistantMemory())
            self.assertEqual(s.action, {"type": "none"})


class TestRefineSearch(unittest.TestCase):
    def test_sets_rerun_with_changed_fields_only(self):
        s = _state()
        A.refine_search(s, {"item_ids": [1], "changes": {"color": " navy ", "keywords": "formal",
                                                          "max_price": 800, "count": 3}})
        out = s.response("ok", "llm")
        self.assertEqual(out["action"], {"type": "rerun", "item_ids": [1],
                                         "items": [{"id": 1, "color": "navy", "keywords": "formal"}],
                                         "budget_text": "under ₹800", "count": 3})
        self.assertEqual(out["memory"]["notes"], "formal")

    def test_clears_marketplace_filter_with_a_note(self):
        s = _state(memory={"marketplaces": ["Myntra"]})
        r = A.refine_search(s, {"changes": {"color": "red"}})
        self.assertEqual(r["note"], "marketplace filter cleared for the new search")
        self.assertEqual(s.memory.marketplaces, [])
        self.assertNotIn("note", A.refine_search(_state(), {"changes": {"color": "red"}}))

    def test_a_later_filter_does_not_replace_the_rerun(self):
        s = _state()
        A.refine_search(s, {"changes": {"color": "blue"}})
        A.filter_results(s, {"max_price": 700})
        action = s.response("ok", "llm")["action"]
        self.assertEqual((action["type"], action["budget_text"]), ("rerun", "under ₹700"))

    def test_errors(self):
        for args in ({"changes": {}}, {"item_ids": [9], "changes": {"color": "red"}},
                     {"changes": {"min_price": 900, "max_price": 100}},
                     {"changes": {"count": 7}}):
            s = _state()
            self.assertIn("error", A.refine_search(s, args), args)
            self.assertEqual(s.action, {"type": "none"})


class TestExplainMatch(unittest.TestCase):
    def test_points_add_up_to_the_total(self):
        r = A.explain_match(_state(), {"item_id": 1, "rank": 1})
        self.assertAlmostEqual(sum(c["points"] for c in r["contributions"]),
                               r["total_pct"], delta=0.5)
        self.assertEqual(r["not_assessable"], ["fabric", "pattern", "fit", "price"])
        self.assertIn("mostly from visual", r["summary"])
        self.assertIn("couldn't be judged", r["summary"])
        self.assertNotIn("order_note", r)

    def test_order_note_only_when_a_lower_rank_scores_higher(self):
        s = _state(results={"1": [_card(499, score=0.70), _card(399, score=0.80),
                                  _card(299, score=0.60)]})
        self.assertEqual(A.explain_match(s, {"item_id": 1, "rank": 2})["order_note"], A.ORDER_NOTE)
        self.assertNotIn("order_note", A.explain_match(s, {"item_id": 1, "rank": 3}))

    def test_rank_out_of_range(self):
        self.assertIn("error", A.explain_match(_state(), {"item_id": 1, "rank": 4}))
        self.assertIn("error", A.explain_match(_state(), {"item_id": 9, "rank": 1}))


class TestRuleBased(unittest.TestCase):
    def _rules(self, message, **kw):
        out = A.rule_based(_req(message, **kw))
        self.assertEqual(out["source"], "rules")
        return out

    def test_budget_phrases_rerun(self):
        self.assertEqual(self._rules("under 1000")["action"]["budget_text"], "under ₹1000")
        self.assertEqual(self._rules("below ₹500")["memory"]["max_price"], 500)

    def test_colour_applies_to_all_pieces(self):
        a = self._rules("same but in blue")["action"]
        self.assertEqual(a["items"], [{"id": 1, "color": "blue"}, {"id": 2, "color": "blue"}])

    def test_option_count(self):
        out = self._rules("show 3 options")
        self.assertEqual((out["action"]["count"], out["memory"]["count"]), (3, 3))

    def test_marketplace_filters(self):
        out = self._rules("only myntra")
        self.assertEqual(out["action"], {"type": "filter", "keep": {"1": [1], "2": []}})

    def test_why_explains_the_requested_rank(self):
        out = self._rules("why is #2 ranked here?")
        self.assertEqual(out["action"], {"type": "none"})
        self.assertTrue(out["reply"].startswith("#2 (Top 1299, Amazon)"))

    def test_gibberish_gets_help(self):
        out = self._rules("asdf qwer")
        self.assertEqual((out["reply"], out["action"]), (A.HELP_REPLY, {"type": "none"}))


class TestAssistantLoop(unittest.TestCase):
    def setUp(self):
        reset_vlm_breaker()
        self.addCleanup(reset_vlm_breaker)
        env = mock.patch.dict(os.environ, {"FSA_TRACE_DIR": tempfile.mkdtemp()})
        env.start()
        self.addCleanup(env.stop)

    def _run_with(self, turns, message="hi", client="fake"):
        self.client = _FakeClient(turns) if client == "fake" else client
        with mock.patch.object(A, "get_openai_client", lambda: self.client), \
                mock.patch.object(A, "get_vlm_model", lambda: "test-model"):
            return _run(A.run_assistant(_req(message)))

    def test_tool_step_then_text(self):
        out = self._run_with([[_tool_call("c1", "filter_results", {"max_price": 1000})],
                              "Here are the ones under ₹1000."])
        self.assertEqual((out["source"], out["reply"]), ("llm", "Here are the ones under ₹1000."))
        self.assertEqual(out["action"]["type"], "filter")
        first, second = self.client.requests
        self.assertEqual([t["function"]["name"] for t in first["tools"]],
                         ["filter_results", "refine_search", "explain_match"])
        tool_msg = second["messages"][-1]
        self.assertEqual((tool_msg["role"], tool_msg["tool_call_id"]), ("tool", "c1"))
        self.assertEqual(json.loads(tool_msg["content"])["shown"], 3)

    def test_text_only_is_a_reply_with_no_action(self):
        out = self._run_with(["Which piece do you mean, the top or the skirt?"])
        self.assertEqual((out["source"], out["action"]), ("llm", {"type": "none"}))

    def test_step_budget_caps_llm_calls(self):
        call = [_tool_call("c", "refine_search", {"changes": {"color": "red"}})]
        out = self._run_with([call] * 5)
        self.assertEqual(len(self.client.requests), A.MAX_STEPS)
        self.assertEqual((out["action"]["type"], out["reply"]), ("rerun", A.FALLBACK_REPLY))

    def test_llm_error_falls_back_to_rules(self):
        out = self._run_with([RuntimeError("provider down")], message="under 1000")
        self.assertEqual((out["source"], out["action"]["budget_text"]), ("rules", "under ₹1000"))

    def test_missing_client_falls_back_to_rules(self):
        out = self._run_with([], message="only myntra", client=None)
        self.assertEqual((out["source"], out["action"]["type"]), ("rules", "filter"))


class _Req:
    def __init__(self, host="203.0.113.9"):
        self.client = SimpleNamespace(host=host) if host else None
        self.headers = {}


class TestAssistantEndpoint(unittest.TestCase):
    def setUp(self):
        security._reset_rate_limits()
        self.addCleanup(security._reset_rate_limits)

    def test_has_its_own_rate_limit_and_loopback_is_exempt(self):
        with mock.patch.dict(os.environ, {"FSA_RATE_LIMIT_ASSISTANT": "1"}), \
                mock.patch.object(assistant_api, "run_assistant",
                                  mock.AsyncMock(return_value={"reply": "ok"})):
            _run(assistant_api.chat(_Req(), _req()))
            with self.assertRaises(HTTPException) as ctx:
                _run(assistant_api.chat(_Req(), _req()))
            self.assertEqual(ctx.exception.status_code, 429)
            security.check_search_rate(_Req(), "ladder")   # separate bucket
            for _ in range(5):
                _run(assistant_api.chat(_Req("127.0.0.1"), _req()))


if __name__ == "__main__":
    unittest.main()
