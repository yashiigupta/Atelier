"""
Per-stage wall-clock instrumentation.

The benchmark reported one number for a search: `elapsed`. That is enough to say
"p95 is 170s" and nothing at all about WHY, so any latency work would have been
guesswork. This records where the time actually goes.

WHAT THE NUMBERS MEAN — read this before quoting them:

  Stage times are OCCUPANCY, not additive cost. The pipeline is concurrent
  (marketplaces fan out together, garments are searched in parallel), so
  `scrape` means "wall-clock during which at least one scrape was in flight",
  and two stages can be in flight at the same instant. Therefore:

      sum(stage seconds) CAN EXCEED wall_clock_s, and that is not a bug.

  `attributed_s` (the sum) and `wall_clock_s` are both reported so the ratio is
  visible instead of implied. A ratio above 1.0 measures concurrency; a ratio
  well below 1.0 means real time is being spent somewhere with no span around
  it, which is the signal to add one.

  Re-entering the same stage concurrently does NOT double-count: occupancy is
  tracked by depth, so overlapping `scrape` spans contribute the union of their
  intervals, once. `calls` counts every entry, so it stays a true invocation
  count (useful on its own for `verify`, where calls == VLM requests).
"""

import logging
import time
from contextlib import contextmanager
from typing import Callable, Dict, Optional

from app.core.logging_config import get_logger

log = get_logger(__name__)

# Canonical pipeline stages, in the order work happens. Shared by the planner,
# the worker and the benchmark aggregator so a stage cannot be named three ways
# and reported as three different things.
STAGES = (
    "decompose",    # image/text -> clothing items (VLM or local parser)
    "segment",      # FASHN human parser
    "crop",         # per-garment crop extraction
    "scrape",       # marketplace fan-out
    "index",        # own visual catalog index lookup
    "gate",         # category/price/dedupe/gender pre-scoring
    "image_fetch",  # product photo downloads
    "embed",        # FashionCLIP scoring of the candidate pool
    "verify",       # VLM verification of the top-K (calls == API requests)
    "score",        # FARS scoring
    "explain",      # winner explanation
)


class SpanRecorder:
    """Accumulates stage occupancy for one search.

    Cheap enough to leave on in production: two clock reads and a dict update
    per span. There is deliberately no enable/disable flag — an instrument you
    have to remember to switch on is an instrument that is off when you need it.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._started = clock()
        # stage -> {"seconds", "calls", "items", "_depth", "_entered"}
        self._stages: Dict[str, dict] = {}
        self._warned: set = set()

    # ------------------------------------------------------------------ #

    def _slot(self, stage: str) -> dict:
        if stage not in STAGES and stage not in self._warned:
            # Record it anyway — dropping timing data is worse than reporting an
            # unexpected key — but say so, because a typo'd stage name would
            # otherwise vanish from every aggregate in silence.
            self._warned.add(stage)
            log.warning(f"SpanRecorder: unknown stage {stage!r}; recording it but "
                        f"no aggregate expects it. Known stages: {', '.join(STAGES)}")
        return self._stages.setdefault(
            stage, {"seconds": 0.0, "calls": 0, "items": 0, "_depth": 0, "_entered": 0.0}
        )

    @contextmanager
    def span(self, stage: str, items: int = 0):
        """Time a stage. Records even if the body raises — a stage that fails
        still consumed the wall-clock, and hiding that would make a timeout look
        like idle time."""
        slot = self._slot(stage)
        slot["calls"] += 1
        slot["items"] += max(0, int(items or 0))
        if slot["_depth"] == 0:
            slot["_entered"] = self._clock()
        slot["_depth"] += 1
        try:
            yield slot
        finally:
            slot["_depth"] -= 1
            if slot["_depth"] == 0:
                slot["seconds"] += self._clock() - slot["_entered"]

    def count(self, stage: str, items: int) -> None:
        """Attribute items to a stage without timing it (e.g. counting products
        scored inside a loop that is already inside a span)."""
        self._slot(stage)["items"] += max(0, int(items or 0))

    # ------------------------------------------------------------------ #

    def elapsed(self) -> float:
        return self._clock() - self._started

    def snapshot(self) -> dict:
        """A JSON-safe view. Stages come back in pipeline order so the output
        reads top-to-bottom the way the request flows."""
        wall = self.elapsed()
        known = [s for s in STAGES if s in self._stages]
        extra = sorted(s for s in self._stages if s not in STAGES)

        stages = {}
        attributed = 0.0
        for name in known + extra:
            slot = self._stages[name]
            secs = round(slot["seconds"], 3)
            attributed += slot["seconds"]
            stages[name] = {
                "seconds": secs,
                "calls": slot["calls"],
                "items": slot["items"],
                "share": round(slot["seconds"] / wall, 3) if wall > 0 else 0.0,
            }

        return {
            "wall_clock_s": round(wall, 3),
            "attributed_s": round(attributed, 3),
            # >1.0 measures concurrency; <1.0 means unspanned time exists.
            "coverage": round(attributed / wall, 3) if wall > 0 else 0.0,
            "stages": stages,
        }


def merge_snapshots(snapshots) -> Optional[dict]:
    """Combine per-query snapshots into one, for aggregate reporting.

    Sums seconds/calls/items per stage and sums wall-clock, so `share` stays
    meaningful across a whole benchmark pass rather than being averaged (an
    average of per-query shares over-weights fast queries)."""
    snapshots = [s for s in (snapshots or []) if s and s.get("stages")]
    if not snapshots:
        return None

    wall = sum(s.get("wall_clock_s", 0.0) for s in snapshots)
    totals: Dict[str, dict] = {}
    for snap in snapshots:
        for name, st in snap["stages"].items():
            agg = totals.setdefault(name, {"seconds": 0.0, "calls": 0, "items": 0})
            agg["seconds"] += st.get("seconds", 0.0)
            agg["calls"] += st.get("calls", 0)
            agg["items"] += st.get("items", 0)

    known = [s for s in STAGES if s in totals]
    extra = sorted(s for s in totals if s not in STAGES)
    stages = {}
    attributed = 0.0
    for name in known + extra:
        agg = totals[name]
        attributed += agg["seconds"]
        stages[name] = {
            "seconds": round(agg["seconds"], 3),
            "calls": agg["calls"],
            "items": agg["items"],
            "share": round(agg["seconds"] / wall, 3) if wall > 0 else 0.0,
        }

    return {
        "wall_clock_s": round(wall, 3),
        "attributed_s": round(attributed, 3),
        "coverage": round(attributed / wall, 3) if wall > 0 else 0.0,
        "queries": len(snapshots),
        "stages": stages,
        "note": ("Stage seconds are wall-clock occupancy under a concurrent "
                 "pipeline, so they may sum to more than wall_clock_s. Compare "
                 "shares between stages, not against 100%."),
    }
