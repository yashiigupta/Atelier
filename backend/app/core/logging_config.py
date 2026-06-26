"""
Logging setup.

The backend previously had 47 bare `print()` calls inside the running web server
and zero use of the logging module: no levels, no timestamps, no module names,
nothing routable or suppressible. Error paths in the planner and worker left a
single unstructured line on stdout as their only trace.

Levels used here:
  DEBUG    per-candidate detail (crops taken, individual scores)
  INFO     lifecycle (model loaded, index enabled, round summaries)
  WARNING  degraded-but-working (bot wall hit, calibration rejected, VLM quota,
           a scraper returning nothing) — this is the level that matters most in
           this codebase, because almost every failure here is silent-by-design
  ERROR    a request or worker actually failed

Configure with FSA_LOG_LEVEL (default INFO). CLI scripts under backend/scripts/
and benchmark/ deliberately keep using print(): their stdout IS the product.
"""

import logging
import os
import sys

_CONFIGURED = False

DEFAULT_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
DEFAULT_DATEFMT = "%H:%M:%S"

# The only accepted level names, so a bad value can never reach setLevel.
_LEVELS = {
    "CRITICAL": logging.CRITICAL, "FATAL": logging.CRITICAL,
    "ERROR": logging.ERROR,
    "WARNING": logging.WARNING, "WARN": logging.WARNING,
    "INFO": logging.INFO,
    "DEBUG": logging.DEBUG,
    "NOTSET": logging.NOTSET,
}

# Root of the logger hierarchy this module configures.
APP_LOGGER = "app"


def configure_logging(level: str = None) -> None:
    """Install a stderr handler on the app logger. Idempotent, and deliberately
    scoped to the `app` logger rather than the root so we don't fight uvicorn's
    own handlers or double-print its access log."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    _CONFIGURED = True

    requested = (level or os.environ.get("FSA_LOG_LEVEL") or "INFO").upper()
    app_logger = logging.getLogger(APP_LOGGER)

    # Install the handler BEFORE resolving the level, so a complaint about a bad
    # level has somewhere to go.
    if not app_logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(DEFAULT_FORMAT, DEFAULT_DATEFMT))
        app_logger.addHandler(handler)

    # `getattr(logging, name)` is not a safe level lookup: the module holds plenty
    # of non-level attributes, and some of them are STRINGS. FSA_LOG_LEVEL=
    # basic_format resolved to logging.BASIC_FORMAT and setLevel raised
    # ValueError — and since configure_logging() runs at import time in main.py,
    # a single typo'd env var took the whole app down with an opaque error.
    # Resolve against the real level names instead.
    resolved = _LEVELS.get(requested)
    app_logger.setLevel(resolved if resolved is not None else logging.INFO)
    if resolved is None:
        app_logger.warning(
            "Unknown log level %r (expected one of %s); using INFO.",
            requested, ", ".join(sorted(_LEVELS)))

    # Don't hand records to the root logger as well — uvicorn configures it, and
    # propagation here produces every line twice.
    app_logger.propagate = False

    # Third-party noise. httpx logs a line per request at INFO, and a single
    # search makes ~120 image requests.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Logger for a module. Pass __name__; the result always sits under `app.`,
    so it inherits the handler configured above.

    The membership test is `== "app" or startswith("app.")`, not
    `startswith("app")`. The looser form let any module whose name merely BEGINS
    with those three letters — "apple_parser", "appointments", "approx.util" —
    escape the hierarchy, which silently swallowed every line it logged."""
    if not (name == APP_LOGGER or name.startswith(APP_LOGGER + ".")):
        name = f"{APP_LOGGER}.{name}"
    return logging.getLogger(name)
