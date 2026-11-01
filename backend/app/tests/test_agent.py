"""
Tests for the tool-calling retrieval agent.

These pin the properties that make it an agent rather than a prompt: tools are
declared as JSON Schema, the model's tool_calls are executed, conversation state
accumulates so the model sees its own history, and control flow follows the
model's choices — bounded by hard budgets.

They also pin the safety contract: the agent is STRICTLY ADDITIVE. If it cannot
run, produces nothing, or errors, the deterministic ladder runs instead, so the
product is never worse than the baseline.

No network and no real LLM: the client is stubbed, and run_round is stubbed to
return synthetic outcomes.
"""

import asyncio
import json
import os
import unittest
from types import SimpleNamespace
from unittest import mock

from app.core.vlm_breaker import VLMUnavailable
from app.planner import agent as agent_mod
from app.planner.agent import MAX_SEARCH_CALLS, RetrievalAgent, TOOLS
from app.planner.worker import RetrievalWorker, RoundOutcome
from app.schemas.fashion import ClothingItem, FARSSubScores, Product, ProductMatch


def _run(coro):
    return asyncio.run(coro)


def _match(score, url="https://m/1", colour=1.0, visual=None):
    v = score if visual is None else visual
    return ProductMatch(
        product=Product(title="Brown Ruffle Top", brand="B", price=499.0, url=url,
                        image_url="https://i/1.jpg", marketplace="Myntra"),
        fars_score=score,
        sub_scores=FARSSubScores(visual=v, color=colour, fabric=0.5, pattern=0.5,
                                 fit=0.5, price=1.0, availability=1.0, total=score),
        explanation="",
    )


def _worker(**kw):
    return RetrievalWorker(
        item_id=1,
        query_item=ClothingItem(id=1, category="Top", color="Brown",
                                gender="Women", confidence=1.0),
        crop_bytes=kw.pop("crop_bytes", b"fake-jpeg-bytes"),
        confidence_threshold=kw.pop("confidence_threshold", 0.90),
        **kw,
    )


# --------------------------------------------------------------------------- #
# A fake OpenAI-compatible client that replays a scripted list of tool calls.
# --------------------------------------------------------------------------- #

def _tool_call(cid, name, args):
    return SimpleNamespace(id=cid, type="function",
                           function=SimpleNamespace(name=name,
                                                    arguments=json.dumps(args)))


class _FakeClient:
    """Replays scripted turns and records the requests it received."""

    def __init__(self, turns):
        self._turns = list(turns)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.requests.append(kwargs)
        turn = self._turns.pop(0) if self._turns else []
        if isinstance(turn, Exception):
            raise turn
        if isinstance(turn, str):   # a plain JSON reply, e.g. the critic's verdict
            msg = SimpleNamespace(content=turn, tool_calls=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])
        msg = SimpleNamespace(content="" if turn else "I think we're done.",
                              tool_calls=turn or None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class _AgentHarness(unittest.TestCase):
    def setUp(self):
        self.rounds = []          # queries actually executed
        self.outcome_queue = []   # optional scripted outcomes

    def _stub_round(self, worker, best_after=None):
        """Replace run_round with a recorder that optionally sets a best match."""
        async def run_round(query, marketplaces=None, include_index_candidates=False):
            self.rounds.append({"query": query, "marketplaces": marketplaces,
                                "index": include_index_candidates})
            outcome = (self.outcome_queue.pop(0) if self.outcome_queue
                       else RoundOutcome(query=query, raw_candidates=10, scored=5))
            if best_after is not None:
                worker.best_overall = best_after
            return outcome
        worker.run_round = run_round

    def _agent(self, worker, turns, **kw):
        client = _FakeClient(turns)
        self._client = client
        patcher = mock.patch.object(agent_mod, "get_openai_client", lambda: client)
        patcher.start()
        self.addCleanup(patcher.stop)
        mp = mock.patch.object(agent_mod, "get_vlm_model", lambda: "test-model")
        mp.start()
        self.addCleanup(mp.stop)
        return RetrievalAgent(worker, **kw)


# --------------------------------------------------------------------------- #

class TestToolContract(unittest.TestCase):
    """The declarations that make this real tool calling."""

    def test_tools_are_valid_json_schema_function_declarations(self):
        names = set()
        for t in TOOLS:
            self.assertEqual(t["type"], "function")
            f = t["function"]
            self.assertTrue(f["name"] and f["description"])
            self.assertEqual(f["parameters"]["type"], "object")
            for req in f["parameters"]["required"]:
                self.assertIn(req, f["parameters"]["properties"])
            names.add(f["name"])
        self.assertEqual(names, {"search_marketplaces", "search_by_image",
                                 "diagnose_top_matches", "finish"})

    def test_marketplace_enum_is_derived_not_hardcoded(self):
        from app.planner.worker import MARKETPLACE_NAMES
        search = next(t for t in TOOLS if t["function"]["name"] == "search_marketplaces")
        enum = search["function"]["parameters"]["properties"]["marketplaces"]["items"]["enum"]
        self.assertEqual(set(enum), set(MARKETPLACE_NAMES))

    def test_tools_are_actually_passed_to_the_model(self):
        # The difference between an agent and a prompt.
        h = _AgentHarness("run")
        h.setUp()
        w = _worker()
        h._stub_round(w)
        a = h._agent(w, [[_tool_call("c1", "finish", {"reason": "done"})]])
        _run(a.run())
        req = h._client.requests[0]
        self.assertIn("tools", req)
        self.assertEqual(req["tool_choice"], "auto")
        self.assertEqual(req["temperature"], 0, "A/B needs deterministic sampling")


class TestModelDrivesControlFlow(_AgentHarness):
    def test_model_chosen_query_is_what_gets_searched(self):
        w = _worker()
        self._stub_round(w, best_after=_match(0.72))
        a = self._agent(w, [
            [_tool_call("c1", "search_marketplaces",
                        {"query": "women brown ruffle blouse", "rationale": "seller wording"})],
            [_tool_call("c2", "finish", {"reason": "good enough"})],
        ])
        _run(a.run())
        self.assertEqual([r["query"] for r in self.rounds],
                         ["women brown ruffle blouse"])

    def test_model_can_target_a_marketplace_subset(self):
        # Something the fixed ladder cannot do at all.
        w = _worker()
        self._stub_round(w, best_after=_match(0.70))
        a = self._agent(w, [
            [_tool_call("c1", "search_marketplaces",
                        {"query": "brown top", "marketplaces": ["Myntra", "Savana"],
                         "rationale": "these two had the best hits"})],
            [_tool_call("c2", "finish", {"reason": "stop"})],
        ])
        _run(a.run())
        self.assertEqual(self.rounds[0]["marketplaces"], ["Myntra", "Savana"])

    def test_conversation_state_accumulates_across_steps(self):
        # The model must see its own prior actions and their results, or it will
        # repeat a query that already failed.
        w = _worker()
        self._stub_round(w, best_after=_match(0.60))
        a = self._agent(w, [
            [_tool_call("c1", "search_marketplaces", {"query": "q1", "rationale": "r1"})],
            [_tool_call("c2", "search_marketplaces", {"query": "q2", "rationale": "r2"})],
            [_tool_call("c3", "finish", {"reason": "stop"})],
        ])
        _run(a.run())
        last = self._client.requests[-1]["messages"]
        roles = [m["role"] for m in last]
        self.assertIn("tool", roles, "tool results must be fed back to the model")
        self.assertGreaterEqual(roles.count("assistant"), 2)
        # The earlier query must still be visible in the transcript.
        self.assertTrue(any("q1" in json.dumps(m) for m in last))

    def test_finish_stops_the_loop_immediately(self):
        w = _worker()
        self._stub_round(w, best_after=_match(0.55))
        a = self._agent(w, [
            [_tool_call("c1", "finish", {"reason": "nothing will help"})],
            [_tool_call("c2", "search_marketplaces", {"query": "never", "rationale": "x"})],
        ])
        _run(a.run())
        self.assertEqual(self.rounds, [], "no search should run after finish")

    def test_target_score_short_circuits_further_searching(self):
        w = _worker(confidence_threshold=0.70)
        self._stub_round(w, best_after=_match(0.85))
        a = self._agent(w, [
            [_tool_call("c1", "search_marketplaces", {"query": "q1", "rationale": "r"})],
            [_tool_call("c2", "search_marketplaces", {"query": "q2", "rationale": "r"})],
        ])
        _run(a.run())
        self.assertEqual(len(self.rounds), 1, "should stop once the target is met")


class TestObservationIsDiagnostic(unittest.TestCase):
    """The observation must let the model tell failure modes apart."""

    def test_gate_drops_are_reported_separately(self):
        o = RoundOutcome(query="q", raw_candidates=200, dropped_category=180,
                         dropped_gender=5, dropped_duplicate=3, scored=12)
        obs = o.as_observation(None)
        self.assertEqual(obs["dropped"]["wrong_category"], 180)
        self.assertEqual(obs["dropped"]["wrong_gender"], 5)
        self.assertEqual(obs["dropped"]["already_seen"], 3)
        self.assertEqual(obs["candidates_returned"], 200)

    def test_best_match_sub_scores_are_exposed(self):
        # Colour at 0 with a decent visual is the "right shape, wrong colour"
        # signal — the single most actionable diagnosis.
        o = RoundOutcome(query="q", scored=5)
        obs = o.as_observation(_match(0.62, colour=0.0, visual=0.78))
        self.assertEqual(obs["best_so_far"]["sub_scores"]["colour"], 0.0)
        self.assertEqual(obs["best_so_far"]["sub_scores"]["visual"], 0.78)

    def test_no_results_yet_is_explicit(self):
        self.assertIsNone(RoundOutcome(query="q").as_observation(None)["best_so_far"])

    def test_titles_returned_are_included(self):
        o = RoundOutcome(query="q", scored=2, sample_titles=["Brown Top (61%)"])
        self.assertIn("top_titles_this_round", o.as_observation(None))


class TestBudgets(_AgentHarness):
    def test_search_calls_are_capped(self):
        w = _worker()
        self._stub_round(w, best_after=_match(0.50))
        # Ask for far more searches than the budget allows.
        turns = [[_tool_call(f"c{i}", "search_marketplaces",
                             {"query": f"q{i}", "rationale": "r"})] for i in range(20)]
        a = self._agent(w, turns, max_steps=20, max_search_calls=3)
        _run(a.run())
        self.assertEqual(len(self.rounds), 3)

    def test_step_budget_is_capped(self):
        w = _worker()
        self._stub_round(w, best_after=_match(0.50))
        turns = [[_tool_call(f"c{i}", "search_marketplaces",
                             {"query": f"q{i}", "rationale": "r"})] for i in range(20)]
        a = self._agent(w, turns, max_steps=2, max_search_calls=99)
        _run(a.run())
        self.assertLessEqual(len(self.rounds), 2)

    def test_default_search_budget_does_not_exceed_the_ladder(self):
        # The agent must not win the A/B by simply searching MORE. Compared
        # against the ladder's widest case — a fully-attributed query, which is
        # what generates its longest variant list — the agent's budget must be no
        # larger. If it wins with less retrieval, it won on decisions.
        rich = RetrievalWorker(
            item_id=1,
            query_item=ClothingItem(
                id=1, category="Kurta Set", color="Rust Orange with white embroidery",
                fabric="Cotton", pattern="Printed", fit="Anarkali", gender="Women",
                keywords="chikankari", confidence=1.0),
            crop_bytes=b"x",
        )
        ladder_max = len(rich.build_query_variants())
        self.assertGreater(ladder_max, 1, "sanity: the rich item should ladder widely")
        self.assertLessEqual(
            MAX_SEARCH_CALLS, ladder_max,
            f"agent budget ({MAX_SEARCH_CALLS}) must not exceed the ladder's "
            f"widest retrieval budget ({ladder_max})")

    def test_image_search_cannot_be_repeated(self):
        w = _worker()
        self._stub_round(w, best_after=_match(0.50))
        a = self._agent(w, [
            [_tool_call("c1", "search_by_image", {"rationale": "text isn't working"})],
            [_tool_call("c2", "search_by_image", {"rationale": "again"})],
            [_tool_call("c3", "finish", {"reason": "stop"})],
        ])
        _run(a.run())
        image_rounds = [r for r in self.rounds if r["index"]]
        self.assertEqual(len(image_rounds), 1,
                         "the index returns the same neighbours; repeating wastes budget")


class TestCritic(_AgentHarness):
    """diagnose_top_matches: one vision call that says WHY the matches fail."""

    def _setup(self, w, best=0.55):
        m = _match(best)
        self._stub_round(w, best_after=m)
        w._scored_by_url[m.product.url] = m
        w._image_cache[m.product.image_url] = b"img"   # so no download is attempted

    @staticmethod
    def _verdict(reason, query="women brown ruffle top"):
        return json.dumps({"reason": reason, "explanation": "shape fine, colour off",
                           "suggested_query": query})

    @staticmethod
    def _diagnose(cid="d1"):
        return [_tool_call(cid, "diagnose_top_matches", {"rationale": "why?"})]

    @staticmethod
    def _search(cid, query):
        return [_tool_call(cid, "search_marketplaces", {"query": query, "rationale": "r"})]

    def _tool_results(self, name):
        last = self._client.requests[-1]["messages"]
        return [json.loads(m["content"]) for m in last
                if m.get("role") == "tool" and m["name"] == name]

    def test_diagnosis_then_corrective_search(self):
        w = _worker()
        self._setup(w)
        a = self._agent(w, [
            self._search("c1", "brown top"), self._diagnose(), self._verdict("wrong_color"),
            self._search("c2", "women brown ruffle top"),
            [_tool_call("c3", "finish", {"reason": "done"})],
        ])
        _run(a.run())
        res = self._tool_results("diagnose_top_matches")[0]
        self.assertEqual(res["reason"], "wrong_colour", "'color' is normalised")
        self.assertIn("search_marketplaces", res["next_action"])
        critic_req = self._client.requests[2]
        images = [p for p in critic_req["messages"][0]["content"] if p["type"] == "image_url"]
        self.assertEqual(len(images), 2, "the crop + one match photo")
        prompt = critic_req["messages"][0]["content"][0]["text"]
        self.assertIn("Image 1:", prompt)
        self.assertNotIn("%", prompt, "no scores, so the critic judges independently")
        self.assertEqual([r["query"] for r in self.rounds], ["brown top", "women brown ruffle top"])
        entry = next(t for t in a.trace if t["action"] == "diagnose_top_matches")
        self.assertEqual(entry["best_pct_before"], 55)
        self.assertEqual(entry["rationale"], "why?")
        self.assertEqual(a.search_calls, 2, "a diagnosis is not a search")

    def test_ok_means_finish(self):
        w = _worker()
        self._setup(w)
        a = self._agent(w, [self._search("c1", "brown top"), self._diagnose(), self._verdict("ok"),
                            [_tool_call("c3", "finish", {"reason": "done"})]])
        _run(a.run())
        self.assertEqual(self._tool_results("diagnose_top_matches")[0]["next_action"], "finish")

    def test_second_diagnosis_is_refused_even_if_the_first_failed(self):
        for first_reply in (self._verdict("wrong_category"), "not json"):
            w = _worker()
            self._setup(w)
            a = self._agent(w, [
                self._search("c1", "brown top"), self._diagnose("d1"), first_reply,
                self._diagnose("d2"), [_tool_call("c3", "finish", {"reason": "done"})],
            ])
            _run(a.run())
            self.assertEqual(len(self._client.requests), 5, "4 agent turns + 1 critic call")
            self.assertIn("already diagnosed", self._tool_results("diagnose_top_matches")[1]["error"])

    def test_bad_critic_reply_is_an_error_not_a_crash(self):
        for reply in ("not json", self._verdict("too_expensive"),
                      VLMUnavailable("breaker open")):
            w = _worker()
            self._setup(w, best=0.61)
            a = self._agent(w, [self._search("c1", "brown top"), self._diagnose(), reply,
                                [_tool_call("c3", "finish", {"reason": "done"})]])
            result = _run(a.run())
            self.assertIn("critic unavailable", self._tool_results("diagnose_top_matches")[0]["error"])
            self.assertIn("error", a.trace[-2], "the failed diagnosis is in the trace")
            self.assertEqual(a.trace[-1]["action"], "finish", "the agent still finishes")
            self.assertAlmostEqual(result.fars_score, 0.61, msg="best match is kept")

    def test_refused_without_a_crop_or_without_matches(self):
        no_crop = _worker(crop_bytes=None)
        self._setup(no_crop)
        no_crop.best_overall = _match(0.55)   # matches exist, the photo doesn't
        for w in (no_crop, _worker()):          # the second has a photo, no matches
            a = self._agent(w, [self._diagnose(), [_tool_call("c3", "finish", {"reason": "x"})]])
            _run(a.run())
            self.assertEqual(len(self._client.requests), 2, "no critic call was made")
            self.assertIn("error", self._tool_results("diagnose_top_matches")[0])

    def test_refused_near_the_deadline_without_using_up_the_diagnosis(self):
        w = _worker()
        self._setup(w)
        a = self._agent(w, [self._search("c1", "brown top"), self._diagnose(),
                            [_tool_call("c3", "finish", {"reason": "done"})]],
                        deadline_s=agent_mod.LLM_TIMEOUT_S - 1)
        _run(a.run())
        self.assertEqual(len(self._client.requests), 3, "no critic call was made")
        self.assertIn("not enough time", self._tool_results("diagnose_top_matches")[0]["error"])
        # With time available again, the one diagnosis is still there to use.
        a.deadline_s = 100
        self._client._turns.append(self._verdict("wrong_pattern"))
        self.assertEqual(_run(a._do_diagnose({}))["reason"], "wrong_pattern")

class TestFallbackContract(_AgentHarness):
    def test_no_vlm_configured_means_no_agent(self):
        w = _worker()
        with mock.patch.object(agent_mod, "get_openai_client", lambda: None):
            result = _run(RetrievalAgent(w).run())
        self.assertIsNone(result, "None signals the caller to run the ladder")

    def test_provider_rejecting_tools_falls_back(self):
        # Some OpenAI-compatible providers 400 on `tools=`. That must degrade to
        # the ladder, not fail the search.
        w = _worker()
        self._stub_round(w)
        a = self._agent(w, [TypeError("unsupported parameter: tools")])
        self.assertIsNone(_run(a.run()))

    def test_agent_that_finds_nothing_falls_back(self):
        w = _worker()
        self._stub_round(w)  # never sets best_overall
        a = self._agent(w, [[_tool_call("c1", "finish", {"reason": "gave up"})]])
        self.assertIsNone(_run(a.run()))

    def test_llm_error_after_finding_results_keeps_them(self):
        w = _worker()
        self._stub_round(w, best_after=_match(0.66))
        a = self._agent(w, [
            [_tool_call("c1", "search_marketplaces", {"query": "q", "rationale": "r"})],
            RuntimeError("gateway timeout"),
        ])
        result = _run(a.run())
        self.assertIsNotNone(result, "a mid-loop failure must not discard good results")
        self.assertAlmostEqual(result.fars_score, 0.66)

    def test_prose_instead_of_tool_calls_does_not_spin(self):
        w = _worker()
        self._stub_round(w, best_after=_match(0.60))
        a = self._agent(w, [[], [], [], []], max_steps=6)
        _run(a.run())
        self.assertLessEqual(len(a.trace), 1)
        self.assertLessEqual(a.steps, 3, "must stop nudging a model that won't act")

    def test_image_search_without_a_crop_is_refused_not_crashed(self):
        w = _worker(crop_bytes=None)
        self._stub_round(w, best_after=_match(0.60))
        a = self._agent(w, [
            [_tool_call("c1", "search_by_image", {"rationale": "try it"})],
            [_tool_call("c2", "finish", {"reason": "stop"})],
        ])
        _run(a.run())
        self.assertEqual(self.rounds, [])
        tool_msgs = [m for req in self._client.requests for m in req["messages"]
                     if m.get("role") == "tool"]
        self.assertTrue(any("error" in m["content"] for m in tool_msgs))

    def test_unknown_tool_name_is_reported_back(self):
        w = _worker()
        self._stub_round(w, best_after=_match(0.60))
        a = self._agent(w, [
            [_tool_call("c1", "hallucinated_tool", {})],
            [_tool_call("c2", "finish", {"reason": "stop"})],
        ])
        _run(a.run())
        tool_msgs = [m for req in self._client.requests for m in req["messages"]
                     if m.get("role") == "tool"]
        self.assertTrue(any("unknown tool" in m["content"] for m in tool_msgs))

    def test_malformed_tool_arguments_do_not_crash(self):
        w = _worker()
        self._stub_round(w, best_after=_match(0.60))
        bad = SimpleNamespace(id="c1", type="function",
                              function=SimpleNamespace(name="search_marketplaces",
                                                       arguments="{not json"))
        a = self._agent(w, [[bad], [_tool_call("c2", "finish", {"reason": "stop"})]])
        _run(a.run())  # must not raise
        tool_msgs = [m for req in self._client.requests for m in req["messages"]
                     if m.get("role") == "tool"]
        self.assertTrue(any("error" in m["content"] for m in tool_msgs))


class TestAgentIsFingerprinted(unittest.TestCase):
    """The agent's prompt and tool definitions decide which queries run, so they
    must be part of the benchmark staleness fingerprint. Omitting them left a hole
    in the exact mechanism built to catch results drifting from code: a prompt
    rewrite would change the numbers while the fingerprint still read 'current'."""

    def test_agent_module_is_in_scoring_sources(self):
        from app.core.provenance import SCORING_SOURCES
        self.assertTrue(
            any(p.endswith(os.path.join("planner", "agent.py")) for p in SCORING_SOURCES),
            "agent.py governs query selection and must be fingerprinted")

    def test_editing_the_agent_changes_the_fingerprint(self):
        # Proves the hash actually covers the file's contents.
        import app.core.provenance as prov
        before = prov.code_fingerprint()
        real_open = open

        def fake_open(path, *a, **kw):
            if str(path).endswith("agent.py") and "b" in (a[0] if a else kw.get("mode", "")):
                import io
                return io.BytesIO(b"# a different system prompt")
            return real_open(path, *a, **kw)

        with mock.patch("builtins.open", fake_open):
            after = prov.code_fingerprint()
        self.assertNotEqual(before, after)


class TestWorkerIntegration(unittest.TestCase):
    def test_strategy_defaults_to_the_deterministic_ladder(self):
        self.assertEqual(_worker().search_strategy, "ladder")

    def test_agent_strategy_is_accepted(self):
        self.assertEqual(_worker(search_strategy="agent").search_strategy, "agent")

    def test_run_agent_returns_false_when_the_agent_cannot_run(self):
        w = _worker(search_strategy="agent")
        with mock.patch.object(agent_mod, "get_openai_client", lambda: None):
            self.assertFalse(_run(w.run_agent()))

    def test_run_agent_swallows_agent_exceptions(self):
        # A broken agent must never take a search down.
        w = _worker(search_strategy="agent")
        with mock.patch.object(agent_mod.RetrievalAgent, "run",
                               side_effect=RuntimeError("boom")):
            self.assertFalse(_run(w.run_agent()))

    def test_both_strategies_share_the_same_scoring_primitive(self):
        # The A/B is only meaningful if the policies differ and nothing else.
        w = _worker()
        self.assertTrue(hasattr(w, "run_round"))
        self.assertTrue(hasattr(w, "finalize"))
        for name in ("_select_color_aware", "_prefer_presentable", "_select_diverse"):
            self.assertTrue(hasattr(w, name))


if __name__ == "__main__":
    unittest.main()
