"""
Shared fetch / crawler engine.

Two-tier strategy so we behave like a *real crawler that can view products*:

  Tier 1 — fast HTTP (httpx): realistic rotating browser headers + retries.
           Works for Amazon search HTML and Myntra's embedded JSON when the
           marketplace serves the datacenter IP without a challenge.

  Tier 2 — headless browser (Playwright, optional): when Tier 1 is
           bot-blocked (captcha / "Robot Check" / empty result set) or the
           page is a JS-rendered SPA (Flipkart, Ajio, Savana), we render the
           page in a real Chromium so the DOM is fully populated and most
           simple bot walls are cleared. Playwright is imported lazily and the
           engine degrades gracefully to Tier 1 if it is not installed.

Nothing here fabricates data — if both tiers fail we return None and the
caller keeps whatever (possibly empty) result it already had.
"""

import asyncio
import random
from typing import Optional

import httpx

from app.core.logging_config import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Header pool — a handful of real, current desktop browser fingerprints. We
# rotate them per request so repeated hits don't look like one scripted client.
# ---------------------------------------------------------------------------
_USER_AGENTS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Safari/605.1.15",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:126.0) Gecko/20100101 Firefox/126.0",
]


def image_headers(referer: Optional[str] = None) -> dict:
    """Headers for downloading a product PHOTO (not a page).

    Exists so the User-Agent lives in exactly one place. The same Chrome UA
    string was copy-pasted verbatim into worker.py, build_index.py,
    label_ui.py and benchmark_runner.py — four copies to update whenever it
    goes stale, and stale UAs are precisely what gets a scraper blocked."""
    return {
        "User-Agent": random.choice(_USER_AGENTS),
        "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
        "Accept-Language": "en-IN,en-GB;q=0.9,en;q=0.8",
        **({"Referer": referer} if referer else {}),
    }


def browser_headers(referer: Optional[str] = None, accept_json: bool = False) -> dict:
    headers = {
        "User-Agent": random.choice(_USER_AGENTS),
        "Accept": (
            "application/json,text/plain,*/*"
            if accept_json
            else "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8"
        ),
        "Accept-Language": "en-IN,en-GB;q=0.9,en;q=0.8",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-User": "?1",
        "Upgrade-Insecure-Requests": "1",
        "Cache-Control": "max-age=0",
    }
    if referer:
        headers["Referer"] = referer
    return headers


# ---------------------------------------------------------------------------
# Bot-wall detection. A 200 response is not proof of success — Amazon and
# Flipkart return challenge/interstitial pages with status 200. These markers
# tell us the HTML is a wall, not a product page, so we escalate to Tier 2.
# ---------------------------------------------------------------------------
_BLOCK_MARKERS = (
    "robot check",
    "captcha",
    "enter the characters you see below",
    "to discuss automated access",
    "sorry, we just need to make sure you're not a robot",
    "request was blocked",
    "access denied",
    "are you a human",
    "px-captcha",
)


def looks_blocked(html: Optional[str]) -> bool:
    if not html:
        return True
    if len(html) < 800:
        return True
    low = html[:20000].lower()
    return any(m in low for m in _BLOCK_MARKERS)


# ---------------------------------------------------------------------------
# Tier 1: httpx
# ---------------------------------------------------------------------------
async def http_get(
    url: str,
    referer: Optional[str] = None,
    accept_json: bool = False,
    timeout: int = 12,
    retries: int = 2,
) -> Optional[httpx.Response]:
    last_exc = None
    for attempt in range(retries + 1):
        try:
            headers = browser_headers(referer, accept_json)
            async with httpx.AsyncClient(
                headers=headers, timeout=timeout, follow_redirects=True
            ) as client:
                resp = await client.get(url)
                if resp.status_code == 200:
                    return resp
                # 503/429 => backoff and retry with a fresh fingerprint
                if resp.status_code in (429, 503) and attempt < retries:
                    await asyncio.sleep(0.6 * (attempt + 1) + random.random() * 0.4)
                    continue
                log.warning(f"fetch_engine: {url} -> HTTP {resp.status_code}")
                return None
        except Exception as e:
            last_exc = e
            if attempt < retries:
                await asyncio.sleep(0.4 * (attempt + 1))
                continue
    if last_exc:
        log.warning(f"fetch_engine: httpx error for {url}: {last_exc}")
    return None


# ---------------------------------------------------------------------------
# Tier 2: Playwright headless browser (lazy, optional, shared instance)
# ---------------------------------------------------------------------------
_PW = None
_BROWSER = None
_PW_FAILED = False
_PW_LOCK = asyncio.Lock()


async def _ensure_browser():
    """Launch one shared headless Chromium. Returns None if Playwright isn't
    installed / can't launch (engine then stays Tier-1 only)."""
    global _PW, _BROWSER, _PW_FAILED
    if _PW_FAILED:
        return None
    if _BROWSER is not None:
        return _BROWSER
    async with _PW_LOCK:
        if _BROWSER is not None:
            return _BROWSER
        try:
            from playwright.async_api import async_playwright

            _PW = await async_playwright().start()
            _BROWSER = await _PW.chromium.launch(
                headless=True,
                args=[
                    "--no-sandbox",
                    "--disable-blink-features=AutomationControlled",
                    "--disable-dev-shm-usage",
                ],
            )
            log.info("fetch_engine: Playwright Chromium launched (Tier-2 rendering enabled).")
            return _BROWSER
        except Exception as e:
            log.warning(
                f"fetch_engine: Playwright unavailable ({e}); staying on HTTP-only. "
                "Install with: pip install playwright && playwright install chromium"
            )
            _PW_FAILED = True
            return None


def render_available() -> bool:
    return not _PW_FAILED


async def render_get(
    url: str,
    referer: Optional[str] = None,
    wait_selector: Optional[str] = None,
    timeout_ms: int = 20000,
) -> Optional[str]:
    """Fully render a page in headless Chromium and return its HTML. Waits for
    `wait_selector` (product tiles) when provided so JS-populated results are
    present before we read the DOM."""
    browser = await _ensure_browser()
    if browser is None:
        return None

    context = None
    try:
        context = await browser.new_context(
            user_agent=random.choice(_USER_AGENTS),
            locale="en-IN",
            viewport={"width": 1366, "height": 900},
            extra_http_headers={"Referer": referer} if referer else None,
        )
        page = await context.new_page()
        await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
        if wait_selector:
            try:
                await page.wait_for_selector(wait_selector, timeout=6000)
            except Exception:
                pass  # selector never appeared; return whatever rendered
        # Nudge lazy-loaded product images / infinite lists
        try:
            await page.evaluate("window.scrollTo(0, document.body.scrollHeight * 0.6)")
            await page.wait_for_timeout(800)
        except Exception:
            pass
        html = await page.content()
        return html
    except Exception as e:
        log.warning(f"fetch_engine: render failed for {url}: {e}")
        return None
    finally:
        if context is not None:
            try:
                await context.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Unified entrypoint used by scrapers
# ---------------------------------------------------------------------------
async def get_html(
    url: str,
    referer: Optional[str] = None,
    wait_selector: Optional[str] = None,
    prefer_render: bool = False,
) -> Optional[str]:
    """Return page HTML, escalating from httpx to a headless browser when the
    fast path is blocked or empty.

    prefer_render=True for JS-rendered SPAs (Flipkart/Ajio/Savana): try the
    browser first, fall back to httpx only if rendering is unavailable.
    """
    if prefer_render:
        html = await render_get(url, referer=referer, wait_selector=wait_selector)
        if html and not looks_blocked(html):
            return html
        resp = await http_get(url, referer=referer)
        return resp.text if resp else None

    # Fast path first
    resp = await http_get(url, referer=referer)
    html = resp.text if resp else None
    if html and not looks_blocked(html):
        return html

    # Blocked / empty -> escalate to the real browser
    log.debug(f"fetch_engine: HTTP path blocked/empty for {url}; escalating to headless browser.")
    rendered = await render_get(url, referer=referer, wait_selector=wait_selector)
    if rendered and not looks_blocked(rendered):
        return rendered
    return html  # may be None or a block page; caller handles gracefully


async def shutdown():
    """Close the shared browser (call on app shutdown)."""
    global _PW, _BROWSER
    try:
        if _BROWSER is not None:
            await _BROWSER.close()
        if _PW is not None:
            await _PW.stop()
    except Exception:
        pass
    _BROWSER = None
    _PW = None
