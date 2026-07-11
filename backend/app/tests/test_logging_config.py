"""
Tests for logging setup — the last untested module.

Low-risk on its face, but it is the module every other module's diagnostics run
through, and the codebase's dominant failure mode is silent degradation: a bot
wall, a rejected calibration, a VLM quota error, a scraper returning nothing. All
of those are WARNING lines and nothing else. If logging is misconfigured, the
project loses the only signal it has.

Writing these found two real defects, both fixed and pinned below:

  A. `get_logger` tested `name.startswith("app")`, so any module whose name merely
     BEGINS with those three letters — "apple_parser", "appointments",
     "approx.util" — got a logger OUTSIDE the configured hierarchy and silently
     lost its handler. Every line it logged vanished.
  B. The level came from `getattr(logging, name, logging.INFO)`, which is not a
     safe lookup: the module holds non-level attributes, some of them strings.
     FSA_LOG_LEVEL=basic_format resolved to `logging.BASIC_FORMAT` and setLevel
     raised ValueError. Since configure_logging() runs at import time in main.py,
     one typo'd env var took the whole app down with an opaque error.

ISOLATION: these tests mutate global logging state, so every one of them saves and
restores the `app` logger's level, handlers and propagate flag, plus the module's
_CONFIGURED latch. Without that they would corrupt every other test in the suite —
which is the trap this file has to avoid rather than demonstrate.
"""

import io
import logging
import os
import unittest
from unittest import mock

from app.core import logging_config as lc


class _LoggingTest(unittest.TestCase):
    """Snapshots and restores all global logging state this module touches."""

    def setUp(self):
        app_logger = logging.getLogger(lc.APP_LOGGER)
        self._saved = {
            "configured": lc._CONFIGURED,
            "level": app_logger.level,
            "handlers": list(app_logger.handlers),
            "propagate": app_logger.propagate,
            "httpx": logging.getLogger("httpx").level,
            "httpcore": logging.getLogger("httpcore").level,
        }
        self.addCleanup(self._restore)

        # Start from a clean slate so each test configures from scratch.
        lc._CONFIGURED = False
        app_logger.handlers = []

    def _restore(self):
        app_logger = logging.getLogger(lc.APP_LOGGER)
        lc._CONFIGURED = self._saved["configured"]
        app_logger.setLevel(self._saved["level"])
        app_logger.handlers = self._saved["handlers"]
        app_logger.propagate = self._saved["propagate"]
        logging.getLogger("httpx").setLevel(self._saved["httpx"])
        logging.getLogger("httpcore").setLevel(self._saved["httpcore"])

    @staticmethod
    def _no_env():
        """Context manager with FSA_LOG_LEVEL unset."""
        patcher = mock.patch.dict(os.environ, {}, clear=False)

        class _Ctx:
            def __enter__(self):
                patcher.start()
                os.environ.pop("FSA_LOG_LEVEL", None)
                return self

            def __exit__(self, *exc):
                patcher.stop()
                return False

        return _Ctx()

    @property
    def app_logger(self):
        return logging.getLogger(lc.APP_LOGGER)

    def _quiet(self) -> io.StringIO:
        """Pre-install a capturing handler so configure_logging() does not add a
        stderr one and its warnings stay out of the suite's output.

        Deliberately not assertLogs: that saves and restores logger.level around
        its block, so any assertion about the LEVEL made afterwards sees the
        restored value rather than what configure_logging() set."""
        stream = io.StringIO()
        self.app_logger.addHandler(logging.StreamHandler(stream))
        return stream


# --------------------------------------------------------------------------- #

class TestLoggerNaming(unittest.TestCase):
    """Defect A. A logger outside the `app` hierarchy has no handler, so
    everything it logs disappears."""

    def test_app_itself_is_left_alone(self):
        self.assertEqual(lc.get_logger("app").name, "app")

    def test_dotted_app_modules_are_left_alone(self):
        self.assertEqual(lc.get_logger("app.planner.worker").name,
                         "app.planner.worker")

    def test_outside_names_are_placed_under_app(self):
        self.assertEqual(lc.get_logger("benchmark.runner").name,
                         "app.benchmark.runner")
        self.assertEqual(lc.get_logger("scripts.build_index").name,
                         "app.scripts.build_index")

    def test_names_that_merely_start_with_app_are_still_namespaced(self):
        # THE regression. `startswith("app")` let all of these through unchanged,
        # stranding them outside the configured hierarchy.
        for name in ("apple_parser", "appointments", "approx.util", "append",
                     "application"):
            self.assertEqual(lc.get_logger(name).name, f"app.{name}", name)

    def test_every_returned_logger_is_inside_the_hierarchy(self):
        for name in ("app", "app.x", "apple", "zzz", "a", ""):
            got = lc.get_logger(name).name
            self.assertTrue(got == "app" or got.startswith("app."),
                            f"{name!r} produced {got!r}, outside the app hierarchy")

    def test_the_same_name_returns_the_same_logger(self):
        self.assertIs(lc.get_logger("app.thing"), lc.get_logger("app.thing"))
        # And the namespaced form is the same object as asking directly.
        self.assertIs(lc.get_logger("thing"), logging.getLogger("app.thing"))


class TestLevelResolution(_LoggingTest):
    """Defect B. configure_logging() runs at import time, so a bad level must
    degrade rather than raise."""

    def test_default_is_info(self):
        with self._no_env():
            lc.configure_logging()
        self.assertEqual(self.app_logger.level, logging.INFO)

    def test_explicit_argument_is_honoured(self):
        lc.configure_logging("DEBUG")
        self.assertEqual(self.app_logger.level, logging.DEBUG)

    def test_level_names_are_case_insensitive(self):
        lc.configure_logging("warning")
        self.assertEqual(self.app_logger.level, logging.WARNING)

    def test_env_var_is_used_when_no_argument_is_given(self):
        with mock.patch.dict(os.environ, {"FSA_LOG_LEVEL": "ERROR"}):
            lc.configure_logging()
        self.assertEqual(self.app_logger.level, logging.ERROR)

    def test_the_argument_beats_the_env_var(self):
        with mock.patch.dict(os.environ, {"FSA_LOG_LEVEL": "ERROR"}):
            lc.configure_logging("DEBUG")
        self.assertEqual(self.app_logger.level, logging.DEBUG)

    def test_all_documented_aliases_resolve(self):
        for name, expected in (("FATAL", logging.CRITICAL),
                               ("WARN", logging.WARNING),
                               ("CRITICAL", logging.CRITICAL),
                               ("NOTSET", logging.NOTSET)):
            lc._CONFIGURED = False
            lc.configure_logging(name)
            self.assertEqual(self.app_logger.level, expected, name)

    def test_an_unknown_level_falls_back_to_info(self):
        self._quiet()
        lc.configure_logging("BOGUS")
        self.assertEqual(self.app_logger.level, logging.INFO)

    def test_a_string_valued_logging_attribute_does_not_crash(self):
        # THE regression: getattr(logging, "BASIC_FORMAT") is a format STRING,
        # and setLevel rejects it. This used to raise ValueError at import time.
        for hostile in ("basic_format", "raise_exceptions", "getLogger",
                        "Formatter", "root"):
            lc._CONFIGURED = False
            self._quiet()
            lc.configure_logging(hostile)         # must not raise
            self.assertEqual(self.app_logger.level, logging.INFO, hostile)

    def test_an_unknown_level_says_so(self):
        # Silently using INFO would hide the operator's typo.
        with self.assertLogs(lc.APP_LOGGER, "WARNING") as cm:
            lc.configure_logging("NOPE")
        joined = " ".join(cm.output)
        self.assertIn("NOPE", joined)
        self.assertIn("INFO", joined)

    def test_a_valid_level_produces_no_warning(self):
        with mock.patch.object(self.app_logger, "warning") as warn:
            lc.configure_logging("DEBUG")
        warn.assert_not_called()

    def test_empty_env_var_is_treated_as_unset(self):
        with mock.patch.dict(os.environ, {"FSA_LOG_LEVEL": ""}):
            lc.configure_logging()
        self.assertEqual(self.app_logger.level, logging.INFO)


class TestHandlerInstallation(_LoggingTest):
    def test_a_stderr_handler_is_installed(self):
        lc.configure_logging()
        self.assertEqual(len(self.app_logger.handlers), 1)
        self.assertIsInstance(self.app_logger.handlers[0], logging.StreamHandler)

    def test_calling_it_twice_does_not_duplicate_handlers(self):
        # Duplicate handlers print every line twice, which is how a log becomes
        # unreadable rather than obviously broken.
        lc.configure_logging()
        lc._CONFIGURED = False           # simulate a second entry point calling in
        lc.configure_logging()
        self.assertEqual(len(self.app_logger.handlers), 1)

    def test_an_existing_handler_is_not_replaced(self):
        existing = logging.StreamHandler(io.StringIO())
        self.app_logger.addHandler(existing)
        lc.configure_logging()
        self.assertEqual(self.app_logger.handlers, [existing])

    def test_propagation_is_disabled(self):
        # uvicorn configures the root logger; propagating would double-print
        # every application line under the server.
        self.app_logger.propagate = True
        lc.configure_logging()
        self.assertFalse(self.app_logger.propagate)

    def test_the_root_logger_is_left_alone(self):
        # Scoped configuration: hijacking root would fight uvicorn's access log.
        root_before = (logging.getLogger().level, list(logging.getLogger().handlers))
        lc.configure_logging()
        self.assertEqual(logging.getLogger().level, root_before[0])
        self.assertEqual(logging.getLogger().handlers, root_before[1])


class TestIdempotence(_LoggingTest):
    def test_the_second_call_is_a_no_op(self):
        # main.py configures at import; the CLI scripts and the benchmark runner
        # each call it too. The first one must win rather than the last.
        lc.configure_logging("ERROR")
        lc.configure_logging("DEBUG")          # latched — should be ignored
        self.assertEqual(self.app_logger.level, logging.ERROR)

    def test_the_latch_is_set_even_when_nothing_changes(self):
        lc.configure_logging()
        self.assertTrue(lc._CONFIGURED)


class TestThirdPartyNoise(_LoggingTest):
    def test_httpx_and_httpcore_are_quietened(self):
        # httpx logs a line per request and one search makes ~120 image
        # downloads, so at INFO the useful output is buried.
        logging.getLogger("httpx").setLevel(logging.DEBUG)
        logging.getLogger("httpcore").setLevel(logging.DEBUG)
        lc.configure_logging()
        self.assertEqual(logging.getLogger("httpx").level, logging.WARNING)
        self.assertEqual(logging.getLogger("httpcore").level, logging.WARNING)

    def test_their_warnings_still_get_through(self):
        # Quietened, not silenced: a bot wall or a transport error is a WARNING
        # and must survive.
        lc.configure_logging()
        self.assertTrue(logging.getLogger("httpx").isEnabledFor(logging.WARNING))


class TestRecordsActuallyReachTheHandler(_LoggingTest):
    """End to end: a module logger emitting a line must produce formatted output.
    Everything above tests configuration; this tests that it works."""

    def _capture(self, level="INFO"):
        stream = io.StringIO()
        lc.configure_logging(level)
        self.app_logger.handlers = [logging.StreamHandler(stream)]
        self.app_logger.handlers[0].setFormatter(
            logging.Formatter(lc.DEFAULT_FORMAT, lc.DEFAULT_DATEFMT))
        return stream

    def test_a_module_logger_emits_through_the_app_handler(self):
        stream = self._capture()
        lc.get_logger("app.tools.search.fetch_engine").warning("bot wall hit")
        out = stream.getvalue()
        self.assertIn("bot wall hit", out)
        self.assertIn("WARNING", out)
        self.assertIn("app.tools.search.fetch_engine", out)

    def test_a_non_app_module_name_still_reaches_the_handler(self):
        # The point of the namespacing fix: this used to go nowhere.
        stream = self._capture()
        lc.get_logger("benchmark.runner").error("run failed")
        self.assertIn("run failed", stream.getvalue())

    def test_the_format_carries_time_level_and_logger_name(self):
        stream = self._capture()
        lc.get_logger("app.x").info("hello")
        line = stream.getvalue().strip()
        self.assertRegex(line, r"^\d{2}:\d{2}:\d{2}\s+INFO\s+app\.x: hello$")

    def test_records_below_the_level_are_dropped(self):
        stream = self._capture("WARNING")
        log = lc.get_logger("app.x")
        log.debug("noise")
        log.info("also noise")
        log.warning("signal")
        out = stream.getvalue()
        self.assertNotIn("noise", out)
        self.assertIn("signal", out)

    def test_debug_level_lets_per_candidate_detail_through(self):
        stream = self._capture("DEBUG")
        lc.get_logger("app.planner.worker").debug("crop taken for item 1")
        self.assertIn("crop taken", stream.getvalue())

    def test_exception_tracebacks_are_included(self):
        # Error paths in the planner and worker rely on this.
        stream = self._capture()
        try:
            raise RuntimeError("scraper exploded")
        except RuntimeError:
            lc.get_logger("app.planner").exception("worker failed")
        out = stream.getvalue()
        self.assertIn("worker failed", out)
        self.assertIn("RuntimeError: scraper exploded", out)
        self.assertIn("Traceback", out)

    def test_percent_style_arguments_are_interpolated(self):
        # print() took comma-separated args; logging takes %-args, and passing
        # them the print way silently loses them.
        stream = self._capture()
        lc.get_logger("app.x").warning("dropped %d of %d candidates", 96, 210)
        self.assertIn("dropped 96 of 210 candidates", stream.getvalue())


class TestModuleContract(unittest.TestCase):
    """Things other modules depend on by name."""

    def test_the_app_logger_root_is_exported(self):
        self.assertEqual(lc.APP_LOGGER, "app")

    def test_the_level_table_covers_the_documented_names(self):
        for name in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            self.assertIn(name, lc._LEVELS)
        for value in lc._LEVELS.values():
            self.assertIsInstance(value, int)

    def test_the_format_includes_the_fields_operators_grep_for(self):
        for field in ("asctime", "levelname", "name", "message"):
            self.assertIn(field, lc.DEFAULT_FORMAT)


if __name__ == "__main__":
    unittest.main()
