"""
Request-level guards: CORS origins, upload validation, and access control for
the endpoints that cost real money.

Context for the choices here. The app previously ran with
`allow_origins=["*"]` plus `allow_credentials=True`, accepted uploads of
unbounded size and arbitrary type straight into memory, and exposed two
unauthenticated POST endpoints that each kick off minutes of live marketplace
scraping and billable VLM calls. On localhost none of that matters. The moment
it is deployed anywhere, all of it does.
"""

import io
import ipaddress
import os
import secrets
from typing import List, Optional

from fastapi import HTTPException, Request, UploadFile

# --------------------------------------------------------------------------- #
# CORS
# --------------------------------------------------------------------------- #

DEFAULT_CORS_ORIGINS = (
    "http://localhost:8000", "http://127.0.0.1:8000",
    "http://localhost:5173", "http://127.0.0.1:5173",
)


def cors_origins() -> List[str]:
    """Allowed origins from FSA_CORS_ORIGINS, else localhost only.

    Deliberately not `["*"]`. The middleware is configured with
    allow_credentials=True, and wildcard-plus-credentials is both a flagged
    anti-pattern and partly inert — Starlette will not echo a wildcard
    Access-Control-Allow-Origin alongside credentials anyway."""
    raw = (os.environ.get("FSA_CORS_ORIGINS") or "").strip()
    if not raw:
        return list(DEFAULT_CORS_ORIGINS)
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    return origins or list(DEFAULT_CORS_ORIGINS)


# --------------------------------------------------------------------------- #
# Upload validation
# --------------------------------------------------------------------------- #

def max_upload_bytes() -> int:
    try:
        mb = float(os.environ.get("FSA_MAX_UPLOAD_MB", "12"))
    except ValueError:
        mb = 12.0
    return int(mb * 1024 * 1024)


# Decompression-bomb ceiling. A ~2 KB PNG can declare a 50000x50000 canvas and
# expand to gigabytes on decode. Pillow's own limit only warns by default, and
# the pipeline called Image.open() -> .convert("RGB") on raw upload bytes before
# any thumbnail, so the full decode happened first.
MAX_IMAGE_PIXELS = 50_000_000        # ~50 MP, far above any real phone photo
ALLOWED_IMAGE_TYPES = {
    "image/jpeg", "image/png", "image/webp", "image/avif",
    "image/heic", "image/heif", "image/gif", "image/bmp", "image/tiff",
}
_CHUNK = 256 * 1024


async def read_image_upload(upload: Optional[UploadFile]) -> Optional[bytes]:
    """Read an uploaded image with size, type and dimension limits enforced.

    Returns None for a missing upload (text-only search is a supported path).
    Raises HTTPException(413/415/400) otherwise. Reads in chunks so an oversized
    body is rejected without ever being fully buffered."""
    if upload is None:
        return None

    declared = (upload.content_type or "").split(";")[0].strip().lower()
    if declared and declared not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported upload type '{declared}'. Expected an image.",
        )

    limit = max_upload_bytes()
    buf = io.BytesIO()
    total = 0
    while True:
        chunk = await upload.read(_CHUNK)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise HTTPException(
                status_code=413,
                detail=f"Image exceeds the {limit // (1024 * 1024)} MB upload limit.",
            )
        buf.write(chunk)
    await upload.seek(0)

    data = buf.getvalue()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded image was empty.")

    _assert_decodable(data)
    return data


def _assert_decodable(data: bytes) -> None:
    """Verify the bytes really are a decodable image of sane dimensions.

    Uses the lazy header read, so this costs nothing: PIL.Image.open() parses
    the header and exposes .size WITHOUT decoding pixels, which is exactly what
    we need to reject a bomb before it is expanded."""
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as probe:
            w, h = probe.size
            fmt = probe.format
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Could not decode the uploaded file as an image.",
        )

    if w <= 0 or h <= 0:
        raise HTTPException(status_code=400, detail="Image has invalid dimensions.")
    if w * h > MAX_IMAGE_PIXELS:
        raise HTTPException(
            status_code=413,
            detail=(f"Image is {w}x{h} ({w * h // 1_000_000} MP), above the "
                    f"{MAX_IMAGE_PIXELS // 1_000_000} MP limit."),
        )
    # Content type can be spoofed; the decoded format cannot.
    if fmt and f"image/{fmt.lower()}" not in ALLOWED_IMAGE_TYPES and fmt.lower() != "mpo":
        raise HTTPException(
            status_code=415, detail=f"Unsupported image format '{fmt}'.")


# --------------------------------------------------------------------------- #
# Access control for expensive endpoints
# --------------------------------------------------------------------------- #

def _is_loopback(host: Optional[str]) -> bool:
    if not host:
        return False
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host in ("localhost", "testclient")


def require_admin(request: Request) -> None:
    """Gate for endpoints that trigger minutes of scraping and paid API calls
    (`/api/benchmark/run`, `/api/index/refresh`).

    Policy, chosen so local development keeps working while a deployed instance
    is not an open scraping proxy:

      FSA_ADMIN_TOKEN set    -> require a matching X-Admin-Token header.
      FSA_ADMIN_TOKEN unset  -> allow loopback callers only; reject the rest.

    Defaulting to "open" would leave the deployed case unprotected, and
    defaulting to "closed" would break the UI button on localhost. Loopback is
    the line that satisfies both."""
    expected = (os.environ.get("FSA_ADMIN_TOKEN") or "").strip()
    if expected:
        provided = (request.headers.get("X-Admin-Token") or "").strip()
        # compare_digest to avoid leaking the token through timing.
        if not provided or not secrets.compare_digest(provided, expected):
            raise HTTPException(
                status_code=401,
                detail="This endpoint requires a valid X-Admin-Token header.",
            )
        return

    client_host = request.client.host if request.client else None
    if not _is_loopback(client_host):
        raise HTTPException(
            status_code=403,
            detail=("This endpoint triggers live scraping and paid API calls, so it is "
                    "restricted to localhost unless FSA_ADMIN_TOKEN is configured."),
        )


# --------------------------------------------------------------------------- #
# Rate limiting for the search endpoint
#
# /api/search/stream had no auth and no rate limit, while the CHEAPER admin
# endpoints (/api/benchmark/run, /api/index/refresh) were gated. That inversion
# became a real exposure once the agent policy was selectable from the UI: one
# anonymous request can now trigger up to ~45 LLM calls (per garment: up to 8
# agent steps, plus verification per round, plus an explanation), so a single
# visitor can drain a paid key.
#
# Deliberately NOT a token for this endpoint — searching is the product, and
# requiring a credential would break the demo. A per-client budget plus a
# concurrency cap bounds the damage while leaving normal use untouched.
#
# CAVEAT: in-process and per-worker. Multi-worker uvicorn multiplies these limits
# by the worker count; a real deployment needs a shared store (Redis) or an
# edge/proxy limit. Stated rather than implied.
# --------------------------------------------------------------------------- #

import time as _time
from collections import defaultdict, deque
from typing import Deque, Dict as _Dict, Tuple

RATE_WINDOW_S = 300.0        # 5-minute sliding window


def _limits() -> _Dict[str, int]:
    """Requests allowed per window, per client, per strategy."""
    def _int(name: str, default: int) -> int:
        try:
            return max(1, int(os.environ.get(name, default)))
        except (TypeError, ValueError):
            return default
    return {
        # The ladder costs scraping plus a couple of VLM calls.
        "ladder": _int("FSA_RATE_LIMIT_LADDER", 12),
        # The agent costs an LLM call PER STEP on top of that.
        "agent": _int("FSA_RATE_LIMIT_AGENT", 4),
        # The refine-chat assistant: at most 3 LLM calls per message, no scraping.
        "assistant": _int("FSA_RATE_LIMIT_ASSISTANT", 20),
    }


def max_concurrent_searches() -> int:
    """Simultaneous searches allowed process-wide. Each one fans out to six
    scrapers and ~120 image downloads, so unbounded concurrency exhausts sockets
    and gets the scrapers rate-limited regardless of any per-client budget."""
    try:
        return max(1, int(os.environ.get("FSA_MAX_CONCURRENT_SEARCHES", 3)))
    except (TypeError, ValueError):
        return 3


_hits: _Dict[Tuple[str, str], Deque[float]] = defaultdict(deque)
_in_flight = 0


def _client_key(request: Request) -> str:
    return (request.client.host if request.client else "unknown") or "unknown"


def check_search_rate(request: Request, strategy: Optional[str]) -> None:
    """Raise 429 if this client has exceeded its budget for `strategy`.

    Loopback is exempt: local development and the benchmark runner both drive
    this endpoint hard, and throttling them would break the tooling without
    protecting anything."""
    host = _client_key(request)
    if _is_loopback(host):
        return

    s = (strategy or "").lower()
    key_strategy = s if s in ("agent", "assistant") else "ladder"
    allowed = _limits()[key_strategy]
    now = _time.monotonic()
    bucket = _hits[(host, key_strategy)]
    while bucket and now - bucket[0] > RATE_WINDOW_S:
        bucket.popleft()

    if len(bucket) >= allowed:
        retry_in = int(RATE_WINDOW_S - (now - bucket[0])) + 1
        raise HTTPException(
            status_code=429,
            detail=(f"Rate limit reached for the '{key_strategy}' search strategy "
                    f"({allowed} per {int(RATE_WINDOW_S / 60)} minutes). "
                    f"Try again in {retry_in}s."),
            headers={"Retry-After": str(retry_in)},
        )
    bucket.append(now)


def acquire_search_slot() -> None:
    """Reserve one of the concurrent-search slots, or raise 503.

    Explicit acquire/release rather than a context manager because the slot must
    be taken BEFORE the StreamingResponse is returned: raising inside the stream
    generator cannot produce a 503, since the response has already committed by
    the time the generator runs. The stream releases it in a finally block.

    Raises rather than queueing — a caller waiting behind two other two-minute
    searches is better served by a clear "busy, retry" than a hanging connection."""
    global _in_flight
    if _in_flight >= max_concurrent_searches():
        raise HTTPException(
            status_code=503,
            detail=("The server is already running the maximum number of "
                    "concurrent searches. Please retry shortly."),
            headers={"Retry-After": "20"},
        )
    _in_flight += 1


def release_search_slot() -> None:
    global _in_flight
    _in_flight = max(0, _in_flight - 1)


def in_flight_searches() -> int:
    """For tests and diagnostics."""
    return _in_flight


def _reset_rate_limits() -> None:
    """Test helper — clears all buckets and the in-flight counter."""
    global _in_flight
    _hits.clear()
    _in_flight = 0
