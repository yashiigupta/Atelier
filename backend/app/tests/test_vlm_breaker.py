"""
Tests for app/core/vlm_breaker.py.

The breaker exists because stage instrumentation measured a quota-exhausted
search spending 15.3s — 24.7% of its wall-clock — on six verification requests
that all returned 429.

But it is a feature that can go wrong in a *quiet* way, and the tests are shaped
around that. Two failure modes matter, in this order:

  1. Over-tripping. If a timeout or a 503 opened the breaker, the whole vision
     pipeline would silently drop to local fallbacks after one network blip. The
     search would still return results, so nothing would look broken — the
     quality would just quietly be worse. Most of `TestClassification` is about
     this, because the classifier is the only thing standing between "latency
     win" and "invisible regression".

  2. Never closing. A breaker that opens and stays open is an off switch. The
     cooldown, the escalation cap and the probe are all tested against an
     injected clock so expiry is actually asserted rather than assumed.
"""

import asyncio
import unittest
from unittest import mock

from app.core import vlm_breaker as vb
from app.core.vlm_breaker import (
    BASE_COOLDOWN_S, DAILY_COOLDOWN_S, MAX_COOLDOWN_S, VLMBreaker,
    VLMUnavailable, get_vlm_breaker, install_vlm_breaker, is_quota_failure,
    reset_vlm_breaker, vlm_chat, vlm_ready,
)


class _FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


class _Err(Exception):
    """Exception carrying an SDK-style status code."""

    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


def _gemini_429():
    """The real shape of the failure this was built for."""
    return _Err(
        "Error code: 429 - [{'error': {'code': 429, 'message': 'You exceeded "
        "your current quota, please check your plan and billing details. "
        "Please retry in 22.576456772s.', 'status': 'RESOURCE_EXHAUSTED', "
        "'details': [{'quotaId': "
        "'GenerateRequestsPerDayPerProjectPerModel-FreeTier'}]}}]",
        status_code=429,
    )


class _BreakerTest(unittest.TestCase):
    def setUp(self):
        reset_vlm_breaker()
        self.addCleanup(reset_vlm_breaker)
        self.clock = _FakeClock()
        self.b = VLMBreaker(clock=self.clock)

    def trip(self, exc=None):
        with self.assertLogs("app.core.vlm_breaker", level="WARNING"):
            return self.b.record_failure(exc or _gemini_429())


# --------------------------------------------------------------------------- #
# Classification — the decision that makes this safe
# --------------------------------------------------------------------------- #

class TestClassification(unittest.TestCase):
    def test_a_429_status_is_a_quota_failure(self):
        self.assertTrue(is_quota_failure(_Err("slow down", status_code=429)))

    def test_the_real_gemini_quota_error_is_recognised(self):
        self.assertTrue(is_quota_failure(_gemini_429()))

    def test_resource_exhausted_text_alone_is_enough(self):
        """Not every SDK surfaces a status code, so text is a second signal."""
        self.assertTrue(is_quota_failure(Exception("status: RESOURCE_EXHAUSTED")))

    def test_openai_style_insufficient_quota_is_recognised(self):
        self.assertTrue(is_quota_failure(Exception("insufficient_quota")))

    def test_classification_is_case_insensitive(self):
        self.assertTrue(is_quota_failure(Exception("Quota Exceeded for project")))

    def test_a_timeout_is_not_a_quota_failure(self):
        self.assertFalse(is_quota_failure(TimeoutError("read timed out")))

    def test_a_500_is_not_a_quota_failure(self):
        self.assertFalse(is_quota_failure(_Err("internal error", status_code=500)))

    def test_a_503_high_demand_is_not_a_quota_failure(self):
        """Observed live alongside the 429s. It means 'try again', not 'you are
        out of budget', and tripping on it would disable the model during a
        transient provider spike."""
        self.assertFalse(is_quota_failure(_Err(
            "This model is currently experiencing high demand. Spikes in demand "
            "are usually temporary. Please try again later. UNAVAILABLE",
            status_code=503)))

    def test_a_dns_error_is_not_a_quota_failure(self):
        self.assertFalse(is_quota_failure(OSError("nodename nor servname provided")))

    def test_a_bad_json_response_is_not_a_quota_failure(self):
        self.assertFalse(is_quota_failure(ValueError("Expecting value: line 1")))

    def test_an_unsupported_parameter_error_is_not_a_quota_failure(self):
        """Providers without tool-calling reject the agent's request. That is a
        capability problem and must not disable decomposition too."""
        self.assertFalse(is_quota_failure(_Err("unsupported parameter: tools",
                                               status_code=400)))

    def test_a_status_code_on_the_response_object_is_read(self):
        exc = Exception("nope")
        exc.response = mock.Mock(status_code=429)
        self.assertTrue(is_quota_failure(exc))

    def test_a_non_integer_code_attribute_does_not_raise(self):
        exc = Exception("nope")
        exc.code = "some_string_code"
        self.assertFalse(is_quota_failure(exc))


# --------------------------------------------------------------------------- #
# Opening
# --------------------------------------------------------------------------- #

class TestOpening(_BreakerTest):
    def test_a_new_breaker_is_closed(self):
        self.assertTrue(self.b.ready())
        self.assertFalse(self.b.is_open())

    def test_a_quota_failure_opens_it(self):
        self.assertTrue(self.trip())
        self.assertTrue(self.b.is_open())
        self.assertFalse(self.b.ready())

    def test_a_transient_failure_does_not_open_it(self):
        self.assertFalse(self.b.record_failure(TimeoutError("timeout")))
        self.assertFalse(self.b.is_open())
        self.assertTrue(self.b.ready())

    def test_opening_is_logged_as_a_warning(self):
        with self.assertLogs("app.core.vlm_breaker", level="WARNING") as cm:
            self.b.record_failure(_gemini_429())
        joined = "\n".join(cm.output)
        self.assertIn("OPEN", joined)
        # The operator needs to know results are degraded, not wrong.
        self.assertIn("fallback", joined.lower())

    def test_the_reason_is_recorded_for_the_report(self):
        self.trip()
        self.assertIn("quota", (self.b.last_reason or "").lower())

    def test_a_per_day_quota_gets_a_long_cooldown(self):
        """Google returns retryDelay ~22s next to a quota id that says PerDay. A
        per-day budget does not refill in 22 seconds, so the hint must not be
        believed as an upper bound."""
        self.trip()
        self.assertGreaterEqual(self.b.remaining_s(), DAILY_COOLDOWN_S)

    def test_a_short_window_limit_gets_the_base_cooldown(self):
        self.trip(_Err("Too many requests, slow down", status_code=429))
        self.assertAlmostEqual(self.b.remaining_s(), BASE_COOLDOWN_S, places=3)

    def test_a_retry_hint_can_extend_the_cooldown(self):
        self.trip(_Err("rate limited. Please retry in 300s", status_code=429))
        self.assertAlmostEqual(self.b.remaining_s(), 300.0, places=3)

    def test_a_retry_hint_can_never_shorten_the_cooldown(self):
        self.trip(_Err("Too many requests. Please retry in 2s", status_code=429))
        self.assertAlmostEqual(self.b.remaining_s(), BASE_COOLDOWN_S, places=3)

    def test_a_retry_hint_is_capped(self):
        self.trip(_Err("rate limited. Please retry in 99999s", status_code=429))
        self.assertLessEqual(self.b.remaining_s(), MAX_COOLDOWN_S)


class TestEscalation(_BreakerTest):
    def _trip_after_cooldown(self):
        self.clock.advance(self.b.remaining_s() + 1)
        return self.trip(_Err("Too many requests", status_code=429))

    def test_consecutive_trips_lengthen_the_cooldown(self):
        self.trip(_Err("Too many requests", status_code=429))
        first = self.b.remaining_s()
        self._trip_after_cooldown()
        self.assertGreater(self.b.remaining_s(), first)

    def test_the_cooldown_is_capped(self):
        self.trip(_Err("Too many requests", status_code=429))
        for _ in range(12):
            self._trip_after_cooldown()
        self.assertLessEqual(self.b.remaining_s(), MAX_COOLDOWN_S)

    def test_the_cap_still_allows_an_eventual_retry(self):
        """A long-running process must not be permanently disabled."""
        self.trip()
        for _ in range(12):
            self._trip_after_cooldown()
        self.clock.advance(MAX_COOLDOWN_S + 1)
        self.assertTrue(self.b.ready())

    def test_a_success_clears_the_escalation(self):
        self.trip(_Err("Too many requests", status_code=429))
        self._trip_after_cooldown()
        self.clock.advance(self.b.remaining_s() + 1)
        self.b.record_success()
        self.trip(_Err("Too many requests", status_code=429))
        self.assertAlmostEqual(self.b.remaining_s(), BASE_COOLDOWN_S, places=3)


class TestClosing(_BreakerTest):
    def test_it_stays_open_for_the_cooldown(self):
        self.trip()
        self.clock.advance(DAILY_COOLDOWN_S / 2)
        self.assertFalse(self.b.ready())

    def test_it_allows_a_request_once_the_cooldown_expires(self):
        self.trip()
        self.clock.advance(self.b.remaining_s() + 1)
        self.assertTrue(self.b.ready())

    def test_only_one_probe_is_allowed_through(self):
        """Six concurrent workers hitting an expired cooldown would otherwise
        send six requests to a provider that has already refused."""
        self.trip()
        self.clock.advance(self.b.remaining_s() + 1)
        self.assertTrue(self.b.ready())
        self.assertFalse(self.b.ready())
        self.assertFalse(self.b.ready())

    def test_a_failed_probe_re_opens_the_breaker(self):
        self.trip()
        self.clock.advance(self.b.remaining_s() + 1)
        self.b.ready()
        self.trip()
        self.assertTrue(self.b.is_open())

    def test_a_successful_probe_closes_the_breaker_fully(self):
        self.trip()
        self.clock.advance(self.b.remaining_s() + 1)
        self.b.ready()
        self.b.record_success()
        self.assertTrue(self.b.ready())
        self.assertTrue(self.b.ready())
        self.assertFalse(self.b.is_open())

    def test_a_transient_failure_while_probing_frees_the_probe_slot(self):
        """A timeout during the probe is no evidence about quota, so the next
        caller should be allowed to try rather than inheriting a longer wait."""
        self.trip()
        self.clock.advance(self.b.remaining_s() + 1)
        self.b.ready()
        self.b.record_failure(TimeoutError("timeout"))
        self.assertTrue(self.b.ready())

    def test_closing_after_a_trip_is_logged(self):
        self.trip()
        self.clock.advance(self.b.remaining_s() + 1)
        self.b.ready()
        with self.assertLogs("app.core.vlm_breaker", level="INFO") as cm:
            self.b.record_success()
        self.assertIn("closing", "\n".join(cm.output).lower())

    def test_remaining_never_goes_negative(self):
        self.trip()
        self.clock.advance(999999.0)
        self.assertEqual(self.b.remaining_s(), 0.0)


class TestState(_BreakerTest):
    def test_state_reports_open_and_remaining(self):
        self.trip()
        state = self.b.state()
        self.assertTrue(state["open"])
        self.assertGreater(state["remaining_s"], 0)
        self.assertEqual(state["trips"], 1)

    def test_state_counts_skipped_requests(self):
        self.b.record_skip()
        self.b.record_skip()
        self.assertEqual(self.b.state()["skipped_requests"], 2)

    def test_state_is_json_safe(self):
        import json
        self.trip()
        json.dumps(self.b.state())

    def test_a_closed_breaker_reports_no_reason(self):
        self.assertIsNone(self.b.state()["last_reason"])


# --------------------------------------------------------------------------- #
# The funnel
# --------------------------------------------------------------------------- #

class _StubClient:
    def __init__(self, exc=None):
        self.calls = 0
        self.exc = exc
        self.chat = self
        self.completions = self

    async def create(self, **kw):
        self.calls += 1
        self.last_kwargs = kw
        if self.exc:
            raise self.exc
        return mock.Mock(choices=[mock.Mock(message=mock.Mock(content="{}"))])


class TestFunnel(unittest.TestCase):
    def setUp(self):
        reset_vlm_breaker()
        self.addCleanup(reset_vlm_breaker)
        self.clock = _FakeClock()
        install_vlm_breaker(VLMBreaker(clock=self.clock))

    def call(self, client):
        return asyncio.run(vlm_chat(client, model="m", messages=[]))

    def test_a_request_passes_through_when_closed(self):
        client = _StubClient()
        self.call(client)
        self.assertEqual(client.calls, 1)

    def test_every_request_gets_a_reply_cap(self):
        """Without max_tokens, OpenRouter reserves the model's full output limit
        against the balance and refuses requests (402) with credits left."""
        client = _StubClient()
        self.call(client)
        self.assertEqual(client.last_kwargs["max_tokens"], vb.VLM_MAX_TOKENS)
        asyncio.run(vlm_chat(client, model="m", messages=[], max_tokens=50))
        self.assertEqual(client.last_kwargs["max_tokens"], 50)

    def test_a_missing_client_raises_rather_than_being_resolved_here(self):
        """The funnel must not fetch its own client: doing so moved the injection
        seam out from under every call site and their tests, so stubbed clients
        were bypassed and real requests went out."""
        with self.assertRaises(VLMUnavailable):
            self.call(None)

    def test_a_quota_failure_propagates_and_opens_the_breaker(self):
        client = _StubClient(exc=_gemini_429())
        with self.assertLogs("app.core.vlm_breaker", level="WARNING"):
            with self.assertRaises(Exception):
                self.call(client)
        self.assertTrue(get_vlm_breaker().is_open())

    def test_the_next_request_is_refused_without_being_sent(self):
        client = _StubClient(exc=_gemini_429())
        with self.assertLogs("app.core.vlm_breaker", level="WARNING"):
            with self.assertRaises(Exception):
                self.call(client)
        client.exc = None
        with self.assertRaises(VLMUnavailable):
            self.call(client)
        self.assertEqual(client.calls, 1)

    def test_a_refusal_is_counted(self):
        client = _StubClient(exc=_gemini_429())
        with self.assertLogs("app.core.vlm_breaker", level="WARNING"):
            with self.assertRaises(Exception):
                self.call(client)
        with self.assertRaises(VLMUnavailable):
            self.call(client)
        self.assertEqual(get_vlm_breaker().state()["skipped_requests"], 1)

    def test_the_refusal_message_says_how_long_is_left(self):
        client = _StubClient(exc=_gemini_429())
        with self.assertLogs("app.core.vlm_breaker", level="WARNING"):
            with self.assertRaises(Exception):
                self.call(client)
        with self.assertRaises(VLMUnavailable) as cm:
            self.call(client)
        self.assertIn("s", str(cm.exception))
        self.assertIn("breaker", str(cm.exception).lower())

    def test_a_transient_failure_leaves_the_funnel_open(self):
        client = _StubClient(exc=TimeoutError("timeout"))
        with self.assertRaises(TimeoutError):
            self.call(client)
        client.exc = None
        self.call(client)
        self.assertEqual(client.calls, 2)

    def test_a_success_after_a_trip_reopens_the_funnel(self):
        client = _StubClient(exc=_gemini_429())
        with self.assertLogs("app.core.vlm_breaker", level="WARNING"):
            with self.assertRaises(Exception):
                self.call(client)
        client.exc = None
        self.clock.advance(MAX_COOLDOWN_S + 1)
        self.call(client)
        self.call(client)
        self.assertEqual(client.calls, 3)

    def test_vlm_unavailable_is_an_ordinary_exception(self):
        """Every call site already wraps its request in a try/except that falls
        back locally, so this must be catchable by those existing handlers."""
        self.assertTrue(issubclass(VLMUnavailable, Exception))

    def test_vlm_ready_tracks_the_breaker(self):
        self.assertTrue(vlm_ready())
        with self.assertLogs("app.core.vlm_breaker", level="WARNING"):
            get_vlm_breaker().record_failure(_gemini_429())
        self.assertFalse(vlm_ready())

    def test_vlm_ready_does_not_consume_the_probe_slot(self):
        """It is a hint. If it reserved the probe, a caller that checked and then
        decided not to call would block the caller that did."""
        with self.assertLogs("app.core.vlm_breaker", level="WARNING"):
            get_vlm_breaker().record_failure(_gemini_429())
        self.clock.advance(MAX_COOLDOWN_S + 1)
        self.assertTrue(vlm_ready())
        self.assertTrue(vlm_ready())
        client = _StubClient()
        self.call(client)
        self.assertEqual(client.calls, 1)

    def test_vlm_ready_ignores_whether_a_client_exists(self):
        """Client presence is each call site's own check. Two places resolving it
        is how a stubbed client gets bypassed."""
        with mock.patch.object(vb, "get_openai_client", lambda: None):
            self.assertTrue(vlm_ready())


class TestCallSitesRespectTheBreaker(unittest.TestCase):
    """Every VLM call site must consult the breaker.

    The verification path is covered in test_verdict_cache.py; these are the
    other three. They were the gaps a mutation run found: breaking each site's
    check individually changed no test, which means each could have been removed
    or never added and the search would just have gone on quietly paying for
    refusals.
    """

    def setUp(self):
        reset_vlm_breaker()
        self.addCleanup(reset_vlm_breaker)
        with self.assertLogs("app.core.vlm_breaker", level="WARNING"):
            get_vlm_breaker().record_failure(_gemini_429())
        self.assertFalse(vlm_ready(), "precondition: the breaker must be open")

    # -- explanation -------------------------------------------------------- #

    def test_the_explanation_falls_back_without_calling_out(self):
        from app.planner import worker as worker_mod
        from app.schemas.fashion import ClothingItem, FARSSubScores, Product, ProductMatch

        client = _StubClient()
        item = ClothingItem(id=1, category="Kurti", color="Blue", confidence=1.0)
        w = worker_mod.RetrievalWorker(item_id=1, query_item=item, crop_bytes=b"C")
        match = ProductMatch(
            product=Product(title="Blue Kurti", brand="B", price=999.0,
                            url="https://x/1", image_url="https://x/1.jpg",
                            marketplace="Myntra"),
            fars_score=0.8,
            sub_scores=FARSSubScores(visual=0.8, color=0.9, fabric=0.5, pattern=0.5,
                                     fit=0.5, price=1.0, availability=1.0, total=0.8),
            explanation="")

        # Spy on the FUNNEL, not on the client. The funnel also refuses while
        # the breaker is open, so "no API call" is true either way — the property
        # unique to the call site's own check is that the funnel is never reached,
        # and therefore the prompt is never built.
        spy = mock.AsyncMock(side_effect=VLMUnavailable("should not be called"))
        with mock.patch.object(worker_mod, "get_openai_client", lambda: client), \
             mock.patch.object(worker_mod, "vlm_chat", spy):
            text = asyncio.run(w.generate_explanation(match))

        spy.assert_not_called()
        self.assertEqual(client.calls, 0)
        # The deterministic fallback is derived from the real sub-scores, so the
        # only thing lost is polish.
        self.assertTrue(text.strip())
        self.assertIn("%", text)

    # -- the agent ---------------------------------------------------------- #

    def test_the_agent_defers_to_the_ladder_without_calling_out(self):
        """The agent's policy IS the model, so with the provider refusing there is
        no agent to run — every step would burn seconds and then fall back
        anyway."""
        from app.planner import agent as agent_mod
        from app.planner import worker as worker_mod
        from app.schemas.fashion import ClothingItem

        client = _StubClient()
        item = ClothingItem(id=1, category="Kurti", color="Blue", confidence=1.0)
        w = worker_mod.RetrievalWorker(item_id=1, query_item=item, crop_bytes=b"C")

        spy = mock.AsyncMock(side_effect=VLMUnavailable("should not be called"))
        with mock.patch.object(agent_mod, "get_openai_client", lambda: client), \
             mock.patch.object(agent_mod, "vlm_chat", spy):
            result = asyncio.run(agent_mod.RetrievalAgent(w).run())

        # Not one step is attempted: without this the agent spends its whole step
        # budget discovering, once per step, what it already knew.
        spy.assert_not_called()
        self.assertIsNone(result, "None is the signal to run the ladder")
        self.assertEqual(client.calls, 0)

    def test_the_worker_still_produces_results_via_the_ladder(self):
        """The end-to-end safety property: a refusing provider costs precision,
        never results."""
        from app.planner import worker as worker_mod
        from app.schemas.fashion import ClothingItem

        item = ClothingItem(id=1, category="Kurti", color="Blue", confidence=1.0)
        w = worker_mod.RetrievalWorker(item_id=1, query_item=item, crop_bytes=b"C",
                                       search_strategy="agent")
        ran = []

        async def fake_ladder():
            ran.append(True)
            w.strategy = "agent+ladder-fallback"

        w.run_ladder = fake_ladder
        asyncio.run(w.execute())
        self.assertTrue(ran, "the ladder must run when the agent cannot")

    # -- decomposition ------------------------------------------------------ #

    def test_image_decomposition_uses_the_local_parser_without_calling_out(self):
        from app.schemas.fashion import ClothingItem, OutfitAnalysis
        from app.tools.vision import vision_tool as vt_mod

        client = _StubClient()
        local = OutfitAnalysis(items=[ClothingItem(id=1, category="Kurti",
                                                  color="Blue", confidence=0.5)])
        tool = vt_mod.VisionTool()

        async def fake_local(_bytes):
            return local

        # A REAL JPEG, not placeholder bytes. With fake bytes, Image.open raises
        # before the funnel is ever reached, so the assertion below would hold
        # even with the breaker check deleted — the test would prove nothing.
        import io as _io
        from PIL import Image as _Image
        buf = _io.BytesIO()
        _Image.new("RGB", (8, 8), (10, 20, 30)).save(buf, format="JPEG")
        jpeg = buf.getvalue()

        spy = mock.AsyncMock(side_effect=VLMUnavailable("should not be called"))
        with mock.patch.object(vt_mod, "get_openai_client", lambda: client), \
             mock.patch.object(vt_mod, "vlm_chat", spy), \
             mock.patch.object(tool, "local_fallback", fake_local):
            result = asyncio.run(tool.analyze_image(jpeg))

        # Never reaching the funnel is what skips the resize + base64 re-encode.
        spy.assert_not_called()
        self.assertEqual(client.calls, 0)
        self.assertEqual(len(result.items), 1)

    def test_text_decomposition_uses_the_local_parser_without_calling_out(self):
        from app.tools.vision import vision_tool as vt_mod

        client = _StubClient()
        tool = vt_mod.VisionTool()
        spy = mock.AsyncMock(side_effect=VLMUnavailable("should not be called"))
        with mock.patch.object(vt_mod, "get_openai_client", lambda: client), \
             mock.patch.object(vt_mod, "vlm_chat", spy):
            result = asyncio.run(tool.decompose_text("a blue cotton kurti"))

        spy.assert_not_called()
        self.assertEqual(client.calls, 0)
        self.assertTrue(result.items, "the local parser must still produce items")

    # -- and they all resume ------------------------------------------------ #

    def test_all_call_sites_resume_once_the_breaker_closes(self):
        """Guards against a fix that turns a cooldown into a permanent opt-out."""
        from app.tools.vision import vision_tool as vt_mod

        clock = _FakeClock()
        install_vlm_breaker(VLMBreaker(clock=clock))
        with self.assertLogs("app.core.vlm_breaker", level="WARNING"):
            get_vlm_breaker().record_failure(_gemini_429())
        clock.advance(MAX_COOLDOWN_S + 1)
        self.assertTrue(vlm_ready())

        client = _StubClient()
        tool = vt_mod.VisionTool()
        with mock.patch.object(vt_mod, "get_openai_client", lambda: client), \
             mock.patch.object(vt_mod, "get_vlm_model", lambda: "m"):
            asyncio.run(tool.decompose_text("a blue cotton kurti"))
        self.assertEqual(client.calls, 1)


class TestSingleton(unittest.TestCase):
    def setUp(self):
        reset_vlm_breaker()
        self.addCleanup(reset_vlm_breaker)

    def test_the_breaker_is_shared_across_the_process(self):
        """The quota is per project, not per search, so one search learning the
        provider is exhausted must inform the next."""
        self.assertIs(get_vlm_breaker(), get_vlm_breaker())

    def test_reset_gives_a_fresh_breaker(self):
        first = get_vlm_breaker()
        reset_vlm_breaker()
        self.assertIsNot(get_vlm_breaker(), first)

    def test_install_replaces_the_singleton(self):
        b = VLMBreaker(clock=_FakeClock())
        install_vlm_breaker(b)
        self.assertIs(get_vlm_breaker(), b)


if __name__ == "__main__":
    unittest.main()
