"""
Tests for the two-tier fetch engine.

This was the largest untested module in the project (283 LOC) and also the most
fragile: it decides whether a marketplace works at all. Its job is to notice that
a 200 response is a bot wall rather than a product page, and to escalate to a
headless browser when it is. Both halves fail silently by design — a missed wall
looks like "no results", and a failed escalation looks the same — so nothing about
a regression here is visible without tests.

No network and no browser: httpx is mocked and Playwright is stubbed. Retry
backoff is patched out so the suite stays fast.
"""

import asyncio
import unittest
from types import SimpleNamespace
from unittest import mock

from app.tools.search import fetch_engine as fe


def _run(coro):
    return asyncio.run(coro)


# --------------------------------------------------------------------------- #
# Fixtures: real shapes of the pages this engine has to recognise.
# --------------------------------------------------------------------------- #

def _pad(s: str, size: int = 1200) -> str:
    """Pad past the 800-char floor so length isn't what triggers detection."""
    return s + ("<!-- filler -->" * ((size // 15) + 1))


AMAZON_ROBOT_CHECK = _pad(
    "<html><head><title>Robot Check</title></head><body>"
    "<h4>Enter the characters you see below</h4>"
    "<p>Sorry, we just need to make sure you're not a robot.</p>"
    "<p>To discuss automated access to Amazon data please contact...</p>"
)

PERIMETERX_CAPTCHA = _pad(
    '<html><body><div id="px-captcha"></div>'
    "<p>Please verify you are a human</p>"
)

CLOUDFLARE_DENIED = _pad(
    "<html><head><title>Access denied</title></head>"
    "<body><h1>Access denied</h1><p>Error code 1020</p>"
)

GOOD_SEARCH_PAGE = _pad(
    '<html><body><div data-component-type="s-search-result">'
    '<h2><span>Women Brown Ruffle Top</span></h2>'
    '<span class="a-price"><span class="a-offscreen">₹1,299.00</span></span>'
    "</div>"
)


class _FakeResponse:
    def __init__(self, status_code=200, text="", content=b""):
        self.status_code = status_code
        self.text = text
        self.content = content or text.encode()


class _FakeClient:
    """Async-context-manager stand-in for httpx.AsyncClient."""

    def __init__(self, script, recorder):
        self._script = script
        self._rec = recorder

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url):
        self._rec["gets"].append(url)
        item = self._script.pop(0) if self._script else _FakeResponse(200, GOOD_SEARCH_PAGE)
        if isinstance(item, Exception):
            raise item
        return item


class _EngineTest(unittest.TestCase):
    """Resets the module's Playwright globals and removes retry sleeps."""

    def setUp(self):
        self._saved = (fe._PW, fe._BROWSER, fe._PW_FAILED)
        fe._PW, fe._BROWSER, fe._PW_FAILED = None, None, False
        sleep = mock.patch.object(fe.asyncio, "sleep", mock.AsyncMock())
        self.sleep = sleep.start()
        self.addCleanup(sleep.stop)

    def tearDown(self):
        fe._PW, fe._BROWSER, fe._PW_FAILED = self._saved

    def _mock_http(self, script):
        """Patch httpx.AsyncClient with a scripted sequence of responses."""
        rec = {"gets": [], "headers": []}

        def factory(**kwargs):
            rec["headers"].append(kwargs.get("headers") or {})
            return _FakeClient(script, rec)

        p = mock.patch.object(fe.httpx, "AsyncClient", factory)
        p.start()
        self.addCleanup(p.stop)
        return rec


# --------------------------------------------------------------------------- #

class TestHeaders(unittest.TestCase):
    def test_browser_headers_look_like_a_real_navigation(self):
        h = fe.browser_headers()
        self.assertIn(h["User-Agent"], fe._USER_AGENTS)
        for key in ("Accept", "Accept-Language", "Sec-Fetch-Mode",
                    "Upgrade-Insecure-Requests"):
            self.assertIn(key, h)
        self.assertIn("text/html", h["Accept"])

    def test_accept_json_switches_the_accept_header(self):
        # Ajio's search is a JSON API; asking for text/html can change what it
        # returns.
        self.assertIn("application/json", fe.browser_headers(accept_json=True)["Accept"])

    def test_referer_is_only_present_when_supplied(self):
        self.assertNotIn("Referer", fe.browser_headers())
        self.assertEqual(
            fe.browser_headers(referer="https://www.google.com/")["Referer"],
            "https://www.google.com/")

    def test_image_headers_ask_for_images(self):
        h = fe.image_headers()
        self.assertIn("image/avif", h["Accept"])
        self.assertIn(h["User-Agent"], fe._USER_AGENTS)

    def test_user_agent_pool_actually_rotates(self):
        # The whole point of the pool: repeated hits must not look like one
        # scripted client. A single-entry pool or a frozen choice defeats it.
        seen = {fe.browser_headers()["User-Agent"] for _ in range(60)}
        self.assertGreater(len(seen), 1)
        self.assertGreater(len(fe._USER_AGENTS), 1)


class TestBlockDetection(unittest.TestCase):
    """A 200 response is not proof of success. This is the check that turns a
    silent 'no results' into an escalation."""

    def test_amazon_robot_check_is_detected(self):
        self.assertTrue(fe.looks_blocked(AMAZON_ROBOT_CHECK))

    def test_perimeterx_captcha_is_detected(self):
        self.assertTrue(fe.looks_blocked(PERIMETERX_CAPTCHA))

    def test_access_denied_is_detected(self):
        self.assertTrue(fe.looks_blocked(CLOUDFLARE_DENIED))

    def test_a_real_search_page_is_not_flagged(self):
        self.assertFalse(fe.looks_blocked(GOOD_SEARCH_PAGE))

    def test_none_and_empty_count_as_blocked(self):
        self.assertTrue(fe.looks_blocked(None))
        self.assertTrue(fe.looks_blocked(""))

    def test_detection_is_case_insensitive(self):
        self.assertTrue(fe.looks_blocked(_pad("<html>ROBOT CHECK</html>")))
        self.assertTrue(fe.looks_blocked(_pad("<html>Captcha Required</html>")))

    def test_suspiciously_short_pages_count_as_blocked(self):
        # A truncated/interstitial response is treated as a wall even without a
        # known marker.
        self.assertTrue(fe.looks_blocked("<html><body>nope</body></html>"))

    def test_short_but_valid_json_is_also_treated_as_blocked(self):
        # KNOWN BEHAVIOUR, pinned deliberately rather than asserted as correct.
        # get_html() is used for Ajio's JSON search API, and the <800-char floor
        # makes a small-but-valid JSON payload (e.g. a genuine zero-result page)
        # look like a wall — so it triggers a pointless headless render. Harmless
        # but wasteful; this test documents it so the cost is visible and any
        # future fix has a place to change the expectation.
        self.assertTrue(fe.looks_blocked('{"products": []}'))

    def test_markers_beyond_the_scan_window_are_missed(self):
        # Only the first 20k characters are scanned, for speed. Pinned so the
        # limitation is explicit rather than surprising.
        html = _pad("<html><body>", 25000) + "robot check</body></html>"
        self.assertGreater(len(html), 20000)
        self.assertFalse(fe.looks_blocked(html))


class TestHttpGet(_EngineTest):
    def test_success_returns_the_response(self):
        self._mock_http([_FakeResponse(200, GOOD_SEARCH_PAGE)])
        resp = _run(fe.http_get("https://x.test/a"))
        self.assertIsNotNone(resp)
        self.assertEqual(resp.status_code, 200)

    def test_hard_error_status_returns_none_without_retrying(self):
        # A 403/404 will not become a 200 on retry; burning attempts on it just
        # slows every search down.
        rec = self._mock_http([_FakeResponse(403, "")])
        self.assertIsNone(_run(fe.http_get("https://x.test/a")))
        self.assertEqual(len(rec["gets"]), 1)

    def test_429_is_retried_then_given_up_on(self):
        rec = self._mock_http([_FakeResponse(429, ""), _FakeResponse(429, ""),
                               _FakeResponse(429, "")])
        self.assertIsNone(_run(fe.http_get("https://x.test/a", retries=2)))
        self.assertEqual(len(rec["gets"]), 3, "retries=2 means 3 attempts")
        self.assertEqual(self.sleep.await_count, 2, "should back off between attempts")

    def test_503_then_success_recovers(self):
        rec = self._mock_http([_FakeResponse(503, ""),
                               _FakeResponse(200, GOOD_SEARCH_PAGE)])
        resp = _run(fe.http_get("https://x.test/a"))
        self.assertIsNotNone(resp)
        self.assertEqual(len(rec["gets"]), 2)

    def test_a_fresh_fingerprint_is_used_on_each_retry(self):
        # Retrying a 503 with the identical User-Agent is unlikely to help; the
        # header pool exists to vary it.
        rec = self._mock_http([_FakeResponse(503, "")] * 3)
        with mock.patch.object(fe.random, "choice",
                               side_effect=fe._USER_AGENTS[:3] * 3):
            _run(fe.http_get("https://x.test/a", retries=2))
        uas = [h.get("User-Agent") for h in rec["headers"]]
        self.assertEqual(len(uas), 3)
        self.assertGreater(len(set(uas)), 1)

    def test_transport_exceptions_are_retried(self):
        rec = self._mock_http([RuntimeError("connection reset"),
                               _FakeResponse(200, GOOD_SEARCH_PAGE)])
        self.assertIsNotNone(_run(fe.http_get("https://x.test/a")))
        self.assertEqual(len(rec["gets"]), 2)

    def test_persistent_exceptions_return_none_rather_than_raising(self):
        # Callers treat None as "no data"; an exception escaping here would take
        # down a whole search because six scrapers run concurrently.
        self._mock_http([RuntimeError("dns fail")] * 3)
        self.assertIsNone(_run(fe.http_get("https://x.test/a", retries=2)))

    def test_retries_zero_means_a_single_attempt(self):
        rec = self._mock_http([_FakeResponse(503, "")])
        self.assertIsNone(_run(fe.http_get("https://x.test/a", retries=0)))
        self.assertEqual(len(rec["gets"]), 1)


class TestBrowserLifecycle(_EngineTest):
    def _stub_playwright(self, launch_error=None, html="<html>rendered</html>"):
        """Install a fake playwright.async_api module."""
        page = SimpleNamespace(
            goto=mock.AsyncMock(),
            wait_for_selector=mock.AsyncMock(),
            evaluate=mock.AsyncMock(),
            wait_for_timeout=mock.AsyncMock(),
            content=mock.AsyncMock(return_value=html),
        )
        context = SimpleNamespace(new_page=mock.AsyncMock(return_value=page),
                                  close=mock.AsyncMock())
        browser = SimpleNamespace(new_context=mock.AsyncMock(return_value=context),
                                  close=mock.AsyncMock())
        chromium = SimpleNamespace(
            launch=mock.AsyncMock(side_effect=launch_error) if launch_error
            else mock.AsyncMock(return_value=browser))
        pw = SimpleNamespace(chromium=chromium, stop=mock.AsyncMock())
        starter = SimpleNamespace(start=mock.AsyncMock(return_value=pw))

        fake_module = SimpleNamespace(async_playwright=lambda: starter)
        p = mock.patch.dict("sys.modules", {"playwright.async_api": fake_module})
        p.start()
        self.addCleanup(p.stop)
        return SimpleNamespace(page=page, context=context, browser=browser,
                               chromium=chromium, pw=pw)

    def test_browser_is_launched_once_and_reused(self):
        stub = self._stub_playwright()
        _run(fe.render_get("https://x.test/1"))
        _run(fe.render_get("https://x.test/2"))
        self.assertEqual(stub.chromium.launch.await_count, 1,
                         "a browser launch costs seconds; it must be shared")

    def test_launch_failure_latches_so_it_is_not_retried_per_request(self):
        # Without the latch, every request would pay a failed browser launch —
        # which is exactly what happened when the chromium build was missing.
        stub = self._stub_playwright(launch_error=RuntimeError("Executable doesn't exist"))
        self.assertIsNone(_run(fe.render_get("https://x.test/1")))
        self.assertIsNone(_run(fe.render_get("https://x.test/2")))
        self.assertEqual(stub.chromium.launch.await_count, 1)
        self.assertFalse(fe.render_available())

    def test_concurrent_first_calls_launch_only_one_browser(self):
        """Six scrapers hit the engine simultaneously on every search, so the
        first request is always a race. Without the lock's double-check each
        would start its own Chromium — several seconds and several hundred MB
        each, for one usable browser."""
        stub = self._stub_playwright()

        async def race():
            return await asyncio.gather(*(fe._ensure_browser() for _ in range(6)))

        browsers = _run(race())
        self.assertEqual(stub.chromium.launch.await_count, 1)
        # Every caller must get the SAME instance, not None for the losers.
        self.assertEqual(len({id(b) for b in browsers}), 1)
        self.assertTrue(all(b is not None for b in browsers))

    def test_ensure_browser_short_circuits_once_latched(self):
        stub = self._stub_playwright()
        fe._PW_FAILED = True
        self.assertIsNone(_run(fe._ensure_browser()))
        stub.chromium.launch.assert_not_awaited()

    def test_render_available_reflects_the_latch(self):
        self.assertTrue(fe.render_available())
        fe._PW_FAILED = True
        self.assertFalse(fe.render_available())

    def test_render_returns_page_html(self):
        self._stub_playwright(html="<html>product page</html>")
        self.assertEqual(_run(fe.render_get("https://x.test/1")),
                         "<html>product page</html>")

    def test_missing_wait_selector_does_not_abort_the_render(self):
        # Selector timeouts are normal on a slow SPA; returning whatever rendered
        # is better than returning nothing.
        stub = self._stub_playwright(html="<html>partial</html>")
        stub.page.wait_for_selector.side_effect = RuntimeError("timeout")
        self.assertEqual(
            _run(fe.render_get("https://x.test/1", wait_selector="a[href*='/p/']")),
            "<html>partial</html>")

    def test_navigation_failure_returns_none_and_closes_the_context(self):
        # A leaked context leaks a browser tab per request.
        stub = self._stub_playwright()
        stub.page.goto.side_effect = RuntimeError("net::ERR_TIMED_OUT")
        self.assertIsNone(_run(fe.render_get("https://x.test/1")))
        stub.context.close.assert_awaited()

    def test_context_is_closed_on_the_success_path_too(self):
        stub = self._stub_playwright()
        _run(fe.render_get("https://x.test/1"))
        stub.context.close.assert_awaited()

    def test_shutdown_closes_and_clears_state(self):
        stub = self._stub_playwright()
        _run(fe.render_get("https://x.test/1"))
        _run(fe.shutdown())
        stub.browser.close.assert_awaited()
        stub.pw.stop.assert_awaited()
        self.assertIsNone(fe._BROWSER)
        self.assertIsNone(fe._PW)

    def test_shutdown_is_safe_when_nothing_was_started(self):
        _run(fe.shutdown())   # must not raise

    def test_shutdown_swallows_close_errors(self):
        stub = self._stub_playwright()
        _run(fe.render_get("https://x.test/1"))
        stub.browser.close.side_effect = RuntimeError("already gone")
        _run(fe.shutdown())   # must not raise
        self.assertIsNone(fe._BROWSER)


class TestEscalation(_EngineTest):
    """get_html()'s decision logic — the part that determines whether a
    bot-walled marketplace produces candidates or silently produces none."""

    def _render(self, html):
        p = mock.patch.object(fe, "render_get", mock.AsyncMock(return_value=html))
        m = p.start()
        self.addCleanup(p.stop)
        return m

    def test_clean_http_response_does_not_pay_for_a_render(self):
        self._mock_http([_FakeResponse(200, GOOD_SEARCH_PAGE)])
        render = self._render("<html>should not be used</html>")
        html = _run(fe.get_html("https://x.test/a"))
        self.assertEqual(html, GOOD_SEARCH_PAGE)
        render.assert_not_awaited()

    def test_bot_wall_escalates_to_the_browser(self):
        self._mock_http([_FakeResponse(200, AMAZON_ROBOT_CHECK)])
        render = self._render(GOOD_SEARCH_PAGE)
        self.assertEqual(_run(fe.get_html("https://x.test/a")), GOOD_SEARCH_PAGE)
        render.assert_awaited()

    def test_http_failure_escalates_to_the_browser(self):
        self._mock_http([_FakeResponse(403, "")])
        self._render(GOOD_SEARCH_PAGE)
        self.assertEqual(_run(fe.get_html("https://x.test/a")), GOOD_SEARCH_PAGE)

    def test_both_tiers_blocked_returns_the_http_body_not_none(self):
        # Deliberate: the caller's parser may still salvage something, and it
        # distinguishes "we got a wall" from "we got nothing at all".
        self._mock_http([_FakeResponse(200, AMAZON_ROBOT_CHECK)])
        self._render(PERIMETERX_CAPTCHA)
        self.assertEqual(_run(fe.get_html("https://x.test/a")), AMAZON_ROBOT_CHECK)

    def test_both_tiers_unavailable_returns_none(self):
        self._mock_http([_FakeResponse(403, "")])
        self._render(None)
        self.assertIsNone(_run(fe.get_html("https://x.test/a")))

    def test_prefer_render_tries_the_browser_first(self):
        # Flipkart/Ajio/Savana are SPAs: the HTTP body has no product tiles, so
        # trying it first is a wasted request.
        rec = self._mock_http([_FakeResponse(200, GOOD_SEARCH_PAGE)])
        render = self._render("<html>" + "x" * 1000 + "rendered tiles</html>")
        html = _run(fe.get_html("https://x.test/a", prefer_render=True))
        self.assertIn("rendered tiles", html)
        render.assert_awaited()
        self.assertEqual(rec["gets"], [], "HTTP should not be hit when render works")

    def test_prefer_render_falls_back_to_http_when_rendering_is_unavailable(self):
        rec = self._mock_http([_FakeResponse(200, GOOD_SEARCH_PAGE)])
        self._render(None)
        self.assertEqual(_run(fe.get_html("https://x.test/a", prefer_render=True)),
                         GOOD_SEARCH_PAGE)
        self.assertEqual(len(rec["gets"]), 1)

    def test_prefer_render_falls_back_when_the_render_is_itself_a_wall(self):
        rec = self._mock_http([_FakeResponse(200, GOOD_SEARCH_PAGE)])
        self._render(CLOUDFLARE_DENIED)
        self.assertEqual(_run(fe.get_html("https://x.test/a", prefer_render=True)),
                         GOOD_SEARCH_PAGE)
        self.assertEqual(len(rec["gets"]), 1)

    def test_wait_selector_and_referer_reach_the_renderer(self):
        self._mock_http([_FakeResponse(200, AMAZON_ROBOT_CHECK)])
        render = self._render(GOOD_SEARCH_PAGE)
        _run(fe.get_html("https://x.test/a", referer="https://www.google.com/",
                         wait_selector="div.tile"))
        render.assert_awaited_with("https://x.test/a",
                                   referer="https://www.google.com/",
                                   wait_selector="div.tile")


class TestNoBrowserRegression(_EngineTest):
    """The failure mode observed in practice: playwright installed but its
    browser binary missing. Every scraper that relies on Tier 2 goes quiet, and
    the only signal is one warning line."""

    def test_engine_still_serves_http_only_when_the_browser_cannot_launch(self):
        fake = SimpleNamespace(async_playwright=lambda: (_ for _ in ()).throw(
            ImportError("No module named 'playwright'")))
        p = mock.patch.dict("sys.modules", {"playwright.async_api": fake})
        p.start()
        self.addCleanup(p.stop)

        self._mock_http([_FakeResponse(200, GOOD_SEARCH_PAGE)])
        self.assertEqual(_run(fe.get_html("https://x.test/a")), GOOD_SEARCH_PAGE)

    def test_a_walled_site_yields_nothing_usable_without_the_browser(self):
        # Documents the real consequence: with Tier 2 unavailable, a bot-walled
        # marketplace returns its wall, the scraper parses zero products, and the
        # search silently loses that marketplace.
        fake = SimpleNamespace(async_playwright=lambda: (_ for _ in ()).throw(
            ImportError("No module named 'playwright'")))
        p = mock.patch.dict("sys.modules", {"playwright.async_api": fake})
        p.start()
        self.addCleanup(p.stop)

        self._mock_http([_FakeResponse(200, AMAZON_ROBOT_CHECK)])
        html = _run(fe.get_html("https://x.test/a"))
        self.assertTrue(fe.looks_blocked(html))
        self.assertFalse(fe.render_available())


if __name__ == "__main__":
    unittest.main()
