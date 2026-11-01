"""
Per-garment decision trace: every search decision, one JSON line each.

WHY THIS EXISTS

The UI log and the agent's in-memory trace show what happened, but they are
shaped for display and vanish with the request. To claim "every agent action is
logged" that claim has to be checkable after the fact, from a file. This module
writes one JSONL file per GARMENT (one RetrievalWorker; a photo with three
garments gives three files) recording:

    search_start / search_end      what was asked for, what came back
    ladder_plan / ladder_round /   the fixed ladder's queries, and the
    ladder_round_skipped           observation each round produced
    agent_tool_call                every tool the agent called, its arguments
                                   and the result it was shown
    agent_* (unavailable, llm_error, no_tool_call, end, ...)
    fallback_to_ladder

Each line is {"ts", "t_s" (seconds since the trace started), "event", ...}.

The trace is an observer, never a dependency: a write that fails for any reason
logs one warning, turns the trace off, and returns False. It never raises into
a search.

FILES
    data/traces/<YYYYmmdd-HHMMSS>-<8 hex>-item<id>.jsonl   (gitignored)
The random part keeps two garments started in the same second apart.
Tracing is ON by default and there is no rotation or cleanup: files accumulate
until deleted. Set FSA_TRACE=0 to turn it off.

ENV
    FSA_TRACE=0          disable (also "false", "off", or empty)
    FSA_TRACE_DIR=...    override the directory
"""

import json
import os
import secrets
import time
from typing import Optional

from app.core.logging_config import get_logger
from app.core.paths import DATA_DIR

log = get_logger(__name__)

_DISABLED_VALUES = {"0", "false", "off", ""}


def trace_enabled() -> bool:
    return os.environ.get("FSA_TRACE", "1").strip().lower() not in _DISABLED_VALUES


def trace_dir() -> str:
    return os.environ.get("FSA_TRACE_DIR") or os.path.join(DATA_DIR, "traces")


class DecisionTrace:
    """Append-only JSONL log of one worker's decisions."""

    def __init__(self, item_id, enabled: Optional[bool] = None,
                 directory: Optional[str] = None):
        self.item_id = item_id
        self._started = time.monotonic()
        enabled = trace_enabled() if enabled is None else bool(enabled)
        # path is None when disabled (or after a failed write). The file itself
        # is only created on the first write, so an unused trace leaves nothing.
        self.path: Optional[str] = None
        if enabled:
            name = (f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(4)}"
                    f"-item{item_id}.jsonl")
            self.path = os.path.join(directory or trace_dir(), name)

    def write(self, event: str, **fields) -> bool:
        """Append one event. Returns True if it was written."""
        if not self.path:
            return False
        try:
            rec = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "t_s": round(time.monotonic() - self._started, 3),
                "event": event,
                **fields,
            }
            # default=str: an odd value (a model object, a set) is written as
            # its text rather than costing the whole line.
            line = json.dumps(rec, default=str, ensure_ascii=False)
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except Exception as e:
            log.warning(f"DecisionTrace: cannot write {self.path} ({e}); "
                        f"tracing disabled for item {self.item_id}.")
            self.path = None
            return False
        return True
