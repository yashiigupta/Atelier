"""
Tests for app/core/timing.py — the per-stage latency instrumentation.

The thing under test is a measuring device, so the tests are mostly about it not
lying: an instrument that silently under-reports is worse than no instrument,
because it redirects optimisation effort at the wrong stage.

Timing is driven by an INJECTED CLOCK wherever the arithmetic is what's being
checked, so the assertions are exact rather than tolerance-based and the suite
stays instant. Two tests use the real clock — the ones whose whole point is that
concurrent asyncio work is not double-counted, which a fake clock cannot show.
"""

import asyncio
import unittest

from app.core.timing import STAGES, SpanRecorder, merge_snapshots


class _FakeClock:
    """Manually advanced monotonic clock."""

    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


class TestSpanArithmetic(unittest.TestCase):
    def setUp(self):
        self.clock = _FakeClock()
        self.rec = SpanRecorder(clock=self.clock)

    def test_a_span_records_its_own_duration(self):
        with self.rec.span("scrape"):
            self.clock.advance(5.0)
        self.assertEqual(self.rec.snapshot()["stages"]["scrape"]["seconds"], 5.0)

    def test_repeated_spans_of_one_stage_accumulate(self):
        for _ in range(3):
            with self.rec.span("scrape"):
                self.clock.advance(2.0)
            self.clock.advance(10.0)  # time outside the span must not count
        stage = self.rec.snapshot()["stages"]["scrape"]
        self.assertEqual(stage["seconds"], 6.0)
        self.assertEqual(stage["calls"], 3)

    def test_time_outside_any_span_is_not_attributed(self):
        self.clock.advance(7.0)
        with self.rec.span("embed"):
            self.clock.advance(3.0)
        snap = self.rec.snapshot()
        self.assertEqual(snap["wall_clock_s"], 10.0)
        self.assertEqual(snap["attributed_s"], 3.0)

    def test_items_are_summed_across_calls(self):
        with self.rec.span("embed", items=40):
            pass
        with self.rec.span("embed", items=60):
            pass
        self.assertEqual(self.rec.snapshot()["stages"]["embed"]["items"], 100)

    def test_count_adds_items_without_timing(self):
        self.rec.count("score", 12)
        self.clock.advance(9.0)
        stage = self.rec.snapshot()["stages"]["score"]
        self.assertEqual(stage["items"], 12)
        self.assertEqual(stage["seconds"], 0.0)

    def test_negative_and_none_item_counts_are_ignored(self):
        with self.rec.span("embed", items=None):
            pass
        with self.rec.span("embed", items=-5):
            pass
        self.rec.count("embed", -3)
        self.assertEqual(self.rec.snapshot()["stages"]["embed"]["items"], 0)

    def test_share_is_the_fraction_of_wall_clock(self):
        with self.rec.span("scrape"):
            self.clock.advance(3.0)
        self.clock.advance(1.0)
        snap = self.rec.snapshot()
        self.assertEqual(snap["wall_clock_s"], 4.0)
        self.assertEqual(snap["stages"]["scrape"]["share"], 0.75)

    def test_elapsed_tracks_the_injected_clock(self):
        self.clock.advance(42.0)
        self.assertEqual(self.rec.elapsed(), 42.0)


class TestOccupancySemantics(unittest.TestCase):
    """Nested/overlapping entries of ONE stage must contribute the union of their
    intervals, not the sum. Without this, concurrency inflates the very stage you
    are trying to measure and makes it look like the bottleneck."""

    def setUp(self):
        self.clock = _FakeClock()
        self.rec = SpanRecorder(clock=self.clock)

    def test_nested_same_stage_counts_wall_clock_once(self):
        with self.rec.span("scrape"):
            self.clock.advance(2.0)
            with self.rec.span("scrape"):
                self.clock.advance(2.0)
            self.clock.advance(2.0)
        # Sum-of-durations would give 8.0 (6 outer + 2 inner).
        self.assertEqual(self.rec.snapshot()["stages"]["scrape"]["seconds"], 6.0)

    def test_nested_same_stage_still_counts_every_call(self):
        with self.rec.span("scrape"):
            with self.rec.span("scrape"):
                pass
        self.assertEqual(self.rec.snapshot()["stages"]["scrape"]["calls"], 2)

    def test_three_deep_nesting_is_still_the_outer_interval(self):
        with self.rec.span("scrape"):
            with self.rec.span("scrape"):
                with self.rec.span("scrape"):
                    self.clock.advance(4.0)
        self.assertEqual(self.rec.snapshot()["stages"]["scrape"]["seconds"], 4.0)

    def test_a_later_span_after_nesting_unwinds_still_records(self):
        """Depth bookkeeping must return to zero, or every later span of that
        stage would be silently dropped."""
        with self.rec.span("scrape"):
            with self.rec.span("scrape"):
                self.clock.advance(1.0)
        self.clock.advance(5.0)
        with self.rec.span("scrape"):
            self.clock.advance(2.0)
        self.assertEqual(self.rec.snapshot()["stages"]["scrape"]["seconds"], 3.0)

    def test_different_stages_may_overlap_and_both_count_fully(self):
        with self.rec.span("scrape"):
            with self.rec.span("verify"):
                self.clock.advance(5.0)
        snap = self.rec.snapshot()
        self.assertEqual(snap["stages"]["scrape"]["seconds"], 5.0)
        self.assertEqual(snap["stages"]["verify"]["seconds"], 5.0)
        # Overlap is real, so attribution exceeds wall-clock. Documented, not a bug.
        self.assertEqual(snap["attributed_s"], 10.0)
        self.assertEqual(snap["coverage"], 2.0)


class TestConcurrentOccupancy(unittest.IsolatedAsyncioTestCase):
    """Real clock, real event loop: the fake-clock tests cannot demonstrate that
    concurrent awaits of the same stage collapse to one interval."""

    async def test_concurrent_legs_of_one_stage_are_not_summed(self):
        rec = SpanRecorder()

        async def leg():
            with rec.span("scrape", items=1):
                await asyncio.sleep(0.05)

        await asyncio.gather(*(leg() for _ in range(4)))
        stage = rec.snapshot()["stages"]["scrape"]
        # Sum-of-durations would be ~0.20s for four concurrent 0.05s legs.
        self.assertLess(stage["seconds"], 0.15)
        self.assertGreaterEqual(stage["seconds"], 0.05)
        self.assertEqual(stage["calls"], 4)
        self.assertEqual(stage["items"], 4)

    async def test_sequential_legs_do_accumulate(self):
        rec = SpanRecorder()
        for _ in range(3):
            with rec.span("verify"):
                await asyncio.sleep(0.02)
        self.assertGreaterEqual(rec.snapshot()["stages"]["verify"]["seconds"], 0.055)


class TestFailurePaths(unittest.TestCase):
    def setUp(self):
        self.clock = _FakeClock()
        self.rec = SpanRecorder(clock=self.clock)

    def test_an_exception_inside_a_span_still_records_the_time(self):
        """A stage that timed out consumed the wall-clock. Losing that would make
        the slowest possible stage report as the cheapest."""
        with self.assertRaises(RuntimeError):
            with self.rec.span("verify"):
                self.clock.advance(30.0)
                raise RuntimeError("provider 429")
        self.assertEqual(self.rec.snapshot()["stages"]["verify"]["seconds"], 30.0)

    def test_an_exception_does_not_corrupt_depth_for_later_spans(self):
        try:
            with self.rec.span("scrape"):
                raise ValueError
        except ValueError:
            pass
        with self.rec.span("scrape"):
            self.clock.advance(4.0)
        self.assertEqual(self.rec.snapshot()["stages"]["scrape"]["seconds"], 4.0)

    def test_cancellation_is_recorded_like_any_other_exception(self):
        with self.assertRaises(asyncio.CancelledError):
            with self.rec.span("scrape"):
                self.clock.advance(3.0)
                raise asyncio.CancelledError()
        self.assertEqual(self.rec.snapshot()["stages"]["scrape"]["seconds"], 3.0)

    def test_zero_wall_clock_does_not_divide_by_zero(self):
        with self.rec.span("scrape"):
            pass
        snap = self.rec.snapshot()
        self.assertEqual(snap["wall_clock_s"], 0.0)
        self.assertEqual(snap["stages"]["scrape"]["share"], 0.0)
        self.assertEqual(snap["coverage"], 0.0)

    def test_empty_recorder_snapshots_cleanly(self):
        snap = self.rec.snapshot()
        self.assertEqual(snap["stages"], {})
        self.assertEqual(snap["attributed_s"], 0.0)


class TestUnknownStages(unittest.TestCase):
    """A typo'd stage name must still be recorded AND must be complained about.
    Dropping it loses data; accepting it in silence means a mistyped stage
    vanishes from every aggregate with nothing to notice."""

    def setUp(self):
        self.clock = _FakeClock()
        self.rec = SpanRecorder(clock=self.clock)

    def test_an_unknown_stage_is_still_recorded(self):
        # Captured rather than allowed to print: an intentional warning that
        # reaches stderr trains the reader to ignore real ones.
        with self.assertLogs("app.core.timing", level="WARNING"):
            with self.rec.span("scrap"):
                self.clock.advance(2.0)
        self.assertEqual(self.rec.snapshot()["stages"]["scrap"]["seconds"], 2.0)

    def test_an_unknown_stage_warns(self):
        with self.assertLogs("app.core.timing", level="WARNING") as cm:
            with self.rec.span("scrap"):
                pass
        self.assertIn("unknown stage", "\n".join(cm.output))

    def test_the_warning_lists_the_valid_stages(self):
        with self.assertLogs("app.core.timing", level="WARNING") as cm:
            with self.rec.span("nope"):
                pass
        joined = "\n".join(cm.output)
        for known in ("scrape", "verify", "embed"):
            self.assertIn(known, joined)

    def test_the_warning_fires_once_per_name_not_once_per_call(self):
        with self.assertLogs("app.core.timing", level="WARNING") as cm:
            for _ in range(5):
                with self.rec.span("scrap"):
                    pass
        self.assertEqual(len(cm.output), 1)

    def test_a_known_stage_never_warns(self):
        with self.assertLogs("app.core.timing", level="WARNING") as cm:
            with self.rec.span("scrape"):
                pass
            # assertLogs fails an empty block, so emit a sentinel of our own.
            import logging
            logging.getLogger("app.core.timing").warning("sentinel")
        self.assertEqual(len(cm.output), 1)
        self.assertIn("sentinel", cm.output[0])

    def test_count_also_validates_the_stage_name(self):
        with self.assertLogs("app.core.timing", level="WARNING"):
            self.rec.count("bogus", 3)


class TestSnapshotOrdering(unittest.TestCase):
    def test_stages_come_back_in_pipeline_order_not_insertion_order(self):
        """The report reads top-to-bottom the way a request flows, so a reader
        does not have to know the pipeline to interpret it."""
        rec = SpanRecorder(clock=_FakeClock())
        for stage in ("explain", "verify", "scrape", "decompose"):
            with rec.span(stage):
                pass
        self.assertEqual(list(rec.snapshot()["stages"]),
                         ["decompose", "scrape", "verify", "explain"])

    def test_unknown_stages_sort_after_known_ones(self):
        rec = SpanRecorder(clock=_FakeClock())
        with self.assertLogs("app.core.timing", level="WARNING"):
            for stage in ("zeta", "verify", "alpha"):
                with rec.span(stage):
                    pass
        self.assertEqual(list(rec.snapshot()["stages"]), ["verify", "alpha", "zeta"])

    def test_every_declared_stage_is_orderable(self):
        rec = SpanRecorder(clock=_FakeClock())
        for stage in reversed(STAGES):
            with rec.span(stage):
                pass
        self.assertEqual(list(rec.snapshot()["stages"]), list(STAGES))


class TestMergeSnapshots(unittest.TestCase):
    def _snap(self, stage, seconds, wall, items=0, calls=1):
        clock = _FakeClock()
        rec = SpanRecorder(clock=clock)
        with rec.span(stage, items=items):
            clock.advance(seconds)
        clock.advance(max(0.0, wall - seconds))
        return rec.snapshot()

    def test_seconds_and_items_are_summed_per_stage(self):
        merged = merge_snapshots([self._snap("scrape", 4.0, 4.0, items=2),
                                  self._snap("scrape", 6.0, 10.0, items=3)])
        stage = merged["stages"]["scrape"]
        self.assertEqual(stage["seconds"], 10.0)
        self.assertEqual(stage["items"], 5)
        self.assertEqual(stage["calls"], 2)

    def test_wall_clock_is_summed_so_share_is_time_weighted(self):
        """Averaging per-query shares would over-weight fast queries; a stage
        that dominates the one slow query is exactly what needs to surface."""
        merged = merge_snapshots([self._snap("scrape", 1.0, 2.0),
                                  self._snap("scrape", 9.0, 18.0)])
        self.assertEqual(merged["wall_clock_s"], 20.0)
        self.assertEqual(merged["stages"]["scrape"]["share"], 0.5)

    def test_queries_counts_the_contributing_snapshots(self):
        merged = merge_snapshots([self._snap("scrape", 1.0, 1.0)] * 3)
        self.assertEqual(merged["queries"], 3)

    def test_stages_present_in_only_one_snapshot_survive(self):
        merged = merge_snapshots([self._snap("scrape", 1.0, 1.0),
                                  self._snap("verify", 2.0, 2.0)])
        self.assertEqual(set(merged["stages"]), {"scrape", "verify"})

    def test_merged_stages_are_in_pipeline_order(self):
        merged = merge_snapshots([self._snap("explain", 1.0, 1.0),
                                  self._snap("scrape", 1.0, 1.0)])
        self.assertEqual(list(merged["stages"]), ["scrape", "explain"])

    def test_empty_and_none_input_return_none(self):
        self.assertIsNone(merge_snapshots([]))
        self.assertIsNone(merge_snapshots(None))

    def test_snapshots_without_stages_are_dropped(self):
        empty = SpanRecorder(clock=_FakeClock()).snapshot()
        self.assertIsNone(merge_snapshots([empty, None, empty]))

    def test_a_stageless_snapshot_does_not_inflate_wall_clock(self):
        """A crashed query contributes no stage data, so letting its wall-clock
        into the denominator would shrink every share."""
        clock = _FakeClock()
        blank = SpanRecorder(clock=clock)
        clock.advance(100.0)
        merged = merge_snapshots([blank.snapshot(), self._snap("scrape", 2.0, 4.0)])
        self.assertEqual(merged["wall_clock_s"], 4.0)
        self.assertEqual(merged["queries"], 1)

    def test_the_note_explains_that_shares_can_exceed_one(self):
        merged = merge_snapshots([self._snap("scrape", 1.0, 1.0)])
        self.assertIn("occupancy", merged["note"])

    def test_coverage_above_one_survives_the_merge(self):
        clock = _FakeClock()
        rec = SpanRecorder(clock=clock)
        with rec.span("scrape"):
            with rec.span("verify"):
                clock.advance(5.0)
        merged = merge_snapshots([rec.snapshot()])
        self.assertEqual(merged["coverage"], 2.0)


class TestSnapshotIsSerialisable(unittest.TestCase):
    def test_a_snapshot_is_json_round_trippable(self):
        """Snapshots travel over SSE and into results.json, so anything
        non-serialisable here breaks the response rather than the metric."""
        import json
        clock = _FakeClock()
        rec = SpanRecorder(clock=clock)
        with rec.span("scrape", items=3):
            clock.advance(1.5)
        snap = rec.snapshot()
        self.assertEqual(json.loads(json.dumps(snap)), snap)

    def test_internal_bookkeeping_does_not_leak_into_the_snapshot(self):
        rec = SpanRecorder(clock=_FakeClock())
        with rec.span("scrape"):
            pass
        self.assertEqual(set(rec.snapshot()["stages"]["scrape"]),
                         {"seconds", "calls", "items", "share"})


if __name__ == "__main__":
    unittest.main()
