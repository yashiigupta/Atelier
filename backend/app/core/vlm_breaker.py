"""
Circuit breaker for the VLM provider.

WHY

Stage instrumentation caught this on its first live run: a search whose daily
quota was already spent burned 15.3s — 24.7% of its total wall-clock — on six
verification requests that every one of them returned 429 for. The provider takes
seconds to say no, the retrieval loop asks once per round, and every answer was
worthless. Under a 120s deadline that time is taken directly from retrieval.

The fix is not a retry policy. It is remembering, for a little while, that the
provider has already said no.

WHAT TRIPS IT — and what deliberately does not

Only failures that mean "you have no budget right now": HTTP 429, or a message
naming an exhausted quota. Those are the failures where an immediate retry is
knowably pointless.

A timeout, a 500, a 503 "high demand", a DNS error and a malformed response all
DO NOT trip it. They are transient and unrelated to budget, and disabling the
whole vision pipeline because one request hit a network blip would trade a small
hiccup for a large, quiet quality regression. This distinction is the entire
reason the breaker is safe to have.

COOLDOWN

The provider's own `retryDelay` hint is honoured when present, but it is not
trusted as an upper bound: Google returns ~20-35s alongside a quota id that says
`...PerDayPerProject...`, and a per-day quota plainly does not refill in 22
seconds. So a per-day exhaustion starts at a deliberately long cooldown, and
consecutive trips escalate geometrically to a cap. One request is allowed through
when a cooldown expires; if it fails, the cooldown grows. A success closes the
breaker and clears the escalation.

SAFETY

Every VLM call site in this project already degrades without the model —
decomposition falls back to the local FASHN parser, verification falls back to
raw embedding cosines, explanation falls back to the deterministic honest
summary, and the agent falls back to the query ladder. So refusing a call can
only ever cost quality, never correctness, which is what makes failing fast here
strictly better than waiting to be told no.
"""

import os
import re
import time
from typing import Callable, Optional

from app.core.config import get_openai_client, get_vlm_model
from app.core.logging_config import get_logger

log = get_logger(__name__)


class VLMUnavailable(RuntimeError):
    """The breaker is open, so no request was sent.

    Deliberately an ordinary exception: every call site already wraps its VLM
    request in a try/except that falls back to a local path, so this integrates
    with the existing degradation instead of needing new branches at five sites.
    """


# Substrings that identify an exhausted budget rather than a transient fault.
# Matched case-insensitively against the exception text.
_QUOTA_MARKERS = (
    "resource_exhausted",
    "insufficient_quota",
    "exceeded your current quota",
    "quota exceeded",
    "rate_limit_exceeded",
    "too many requests",
)

# A quota id / message naming a per-day budget. Google's retryDelay is short even
# for these, so it must not be believed.
_DAILY_MARKERS = ("perday", "per day", "requests_per_day", "daily limit")

BASE_COOLDOWN_S = 60.0        # first trip on a short-window limit
DAILY_COOLDOWN_S = 900.0      # first trip when a per-day budget is named
MAX_COOLDOWN_S = 1800.0       # hard cap, so a long run always retries eventually
# Default reply cap for every VLM request (callers may pass their own max_tokens).
# Generous because Gemini 2.5's thinking tokens count against it.
VLM_MAX_TOKENS = int(os.environ.get("FSA_VLM_MAX_TOKENS", "8192"))
ESCALATION = 2.0              # multiplier per consecutive trip

_RETRY_DELAY_RE = re.compile(r"retry\s*(?:in|delay['\"]?\s*[:=]\s*['\"]?)\s*"
                             r"(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)


def _text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}".lower()


def _status_code(exc: BaseException) -> Optional[int]:
    """HTTP status from an OpenAI-SDK-style exception, if it carries one."""
    for attr in ("status_code", "http_status", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def is_quota_failure(exc: BaseException) -> bool:
    """True only for 'you have no budget right now'.

    Kept as a module-level function so the classification is testable on its own
    — it is the one decision that determines whether the breaker is a latency
    win or a silent quality regression."""
    if _status_code(exc) == 429:
        return True
    return any(marker in _text(exc) for marker in _QUOTA_MARKERS)


def _names_daily_quota(exc: BaseException) -> bool:
    return any(marker in _text(exc).replace("-", "").replace("_", "")
               for marker in (m.replace("_", "").replace(" ", "")
                              for m in _DAILY_MARKERS))


def _retry_delay_s(exc: BaseException) -> Optional[float]:
    match = _RETRY_DELAY_RE.search(f"{exc}")
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


class VLMBreaker:
    """Closed -> open on a quota failure -> one probe when the cooldown expires."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._open_until: float = 0.0
        self._trips = 0            # consecutive trips, drives the escalation
        self._probing = False      # a probe request is in flight
        self.skipped = 0           # requests refused without being sent
        self.last_reason: Optional[str] = None

    # ------------------------------------------------------------------ #

    def remaining_s(self) -> float:
        return max(0.0, self._open_until - self._clock())

    def is_open(self) -> bool:
        return self.remaining_s() > 0

    def ready(self) -> bool:
        """Can a request be sent right now?

        Once the cooldown expires this returns True for ONE caller — the probe —
        and keeps refusing the rest until that probe reports back. Without the
        guard, every concurrent worker would probe simultaneously and a single
        expired cooldown would cost a burst of requests instead of one."""
        if self.is_open():
            return False
        if self._trips and self._probing:
            return False
        if self._trips:
            self._probing = True
        return True

    # ------------------------------------------------------------------ #

    def record_success(self) -> None:
        self._probing = False
        if self._trips:
            log.info(f"VLM breaker: provider responded again after "
                     f"{self._trips} trip(s); closing.")
        self._trips = 0
        self._open_until = 0.0
        self.last_reason = None

    def record_failure(self, exc: BaseException) -> bool:
        """Returns True if this failure opened (or re-opened) the breaker.

        A non-quota failure clears the probe flag but does NOT trip: a timeout
        while half-open should let the next caller try, not extend a cooldown it
        has no evidence for."""
        self._probing = False
        if not is_quota_failure(exc):
            return False

        self._trips += 1
        base = DAILY_COOLDOWN_S if _names_daily_quota(exc) else BASE_COOLDOWN_S
        cooldown = min(MAX_COOLDOWN_S, base * (ESCALATION ** (self._trips - 1)))
        # The provider's hint can only ever EXTEND the wait. Believing it as an
        # upper bound is how a per-day exhaustion gets probed every 22s all day.
        hint = _retry_delay_s(exc)
        if hint:
            cooldown = max(cooldown, min(MAX_COOLDOWN_S, hint))

        self._open_until = self._clock() + cooldown
        self.last_reason = f"{type(exc).__name__}: {exc}"[:200]
        log.warning(
            f"VLM breaker OPEN for {int(cooldown)}s after quota failure "
            f"(trip {self._trips}): {self.last_reason}. Local fallbacks will be "
            f"used until it closes — results stay correct but less precise."
        )
        return True

    def record_skip(self) -> None:
        self.skipped += 1

    # ------------------------------------------------------------------ #

    def state(self) -> dict:
        return {
            "open": self.is_open(),
            "remaining_s": round(self.remaining_s(), 1),
            "trips": self._trips,
            "skipped_requests": self.skipped,
            "last_reason": self.last_reason,
        }


# --------------------------------------------------------------------------- #
# Process-wide singleton — the quota is per project, not per search
# --------------------------------------------------------------------------- #

_breaker: Optional[VLMBreaker] = None


def get_vlm_breaker() -> VLMBreaker:
    global _breaker
    if _breaker is None:
        _breaker = VLMBreaker()
    return _breaker


def reset_vlm_breaker() -> None:
    """Drop the singleton. For tests and for scripts that want a clean slate.

    Tests MUST call this: the breaker is process-wide, so one test that trips it
    would otherwise have every later test's request refused — passing alone and
    failing as a suite."""
    global _breaker
    _breaker = None


def install_vlm_breaker(breaker: VLMBreaker) -> None:
    """Replace the singleton with a specific instance.

    Exists so tests can supply a controllable clock. A cooldown that can only be
    waited out in real time is a cooldown whose expiry is untested, and "does it
    ever close again?" is the question that decides whether this is a circuit
    breaker or an off switch."""
    global _breaker
    _breaker = breaker


def vlm_ready() -> bool:
    """Non-consuming check: is the provider worth calling right now?

    Answers only "is the breaker closed". Whether a client EXISTS is deliberately
    not checked here — every call site already resolves and checks its own client,
    and having two places resolve it is how a test's stubbed client ends up
    bypassed while the real one gets called.

    Does not reserve the probe slot, so a True here can still be refused by
    vlm_chat under concurrency. Treat it as a hint and keep the fallback path."""
    return not get_vlm_breaker().is_open()


async def vlm_chat(client, **kwargs):
    """The single funnel for every VLM request in the project.

    Enforces the breaker and records the outcome, so no call site can forget to
    report a failure — the failure mode that would leave the breaker permanently
    open and the whole thing decorative.

    The client is PASSED IN rather than resolved here. Resolving it internally
    looked tidier but moved the injection seam: call sites (and their tests) hold
    a client they have already checked, and a funnel that quietly fetched a
    different one meant a stubbed client was ignored and real requests went out.
    """
    breaker = get_vlm_breaker()
    if client is None:
        raise VLMUnavailable("no VLM client is configured")

    if not breaker.ready():
        breaker.record_skip()
        raise VLMUnavailable(
            f"VLM circuit breaker open for another {int(breaker.remaining_s())}s "
            f"(quota); skipping the request instead of waiting for a refusal"
        )

    # Cap the reply length. Without max_tokens, OpenRouter reserves the model's
    # maximum output (65k tokens) against the balance and rejects requests (402)
    # long before the credits are really used up.
    kwargs.setdefault("max_tokens", VLM_MAX_TOKENS)
    try:
        response = await client.chat.completions.create(**kwargs)
    except Exception as e:
        breaker.record_failure(e)
        raise
    breaker.record_success()
    return response
