"""
Tests for the visual-score calibration loader.

Written because this failed silently for weeks: clip_calibration.json carried no
"model" key, so the model-match guard rejected it on EVERY load, every visual
score came from the crude linear fallback, and the only trace was one line on
stdout. A fitted curve nobody notices isn't being used is worse than no fitted
curve, so the contract is pinned here.

These tests deliberately avoid loading a real model — they exercise the loader's
logic against injected state, so the suite stays fast.
"""

import json
import os
import unittest
from unittest import mock

from app.tools.ranking import embedding_ranker as er


class TestCalibrationFileContract(unittest.TestCase):
    """Pure file checks — no torch, no model load."""

    def setUp(self):
        with open(er.CALIBRATION_PATH) as f:
            self.cal = json.load(f)

    def test_calibration_file_declares_a_model(self):
        # THE regression. Without this key, _load_calibration's
        # `if cal_model and ...` is falsy and the fitted curve is discarded.
        self.assertIn("model", self.cal,
                      "calibration must name the model it was fit for, or it "
                      "will be silently rejected at load time")
        self.assertTrue(self.cal["model"])

    def test_stamped_model_is_one_we_can_actually_load(self):
        self.assertIn(self.cal["model"], er.DEFAULT_MODEL_PRIORITY)

    def test_default_priority_leads_with_the_calibrated_model(self):
        # If the load order leads with a model we have no calibration for, the
        # guard correctly rejects the calibration and we silently run on the
        # linear default — the exact failure this suite exists to prevent.
        self.assertEqual(er._model_priority()[0], self.cal["model"])

    def test_logistic_params_are_present_and_finite(self):
        self.assertEqual(self.cal["type"], "logistic")
        for k in ("a", "b"):
            self.assertIsInstance(self.cal[k], (int, float))


class TestModelPriority(unittest.TestCase):
    def test_env_var_pins_a_model_to_the_front(self):
        with mock.patch.dict(os.environ, {"FSA_EMBEDDING_MODEL": er.MARQO_FASHION_ID}):
            order = er._model_priority()
        self.assertEqual(order[0], er.MARQO_FASHION_ID)
        # The others remain as fallbacks, without duplication.
        self.assertEqual(len(order), len(set(order)))
        self.assertIn(er.FASHION_CLIP_ID, order)

    def test_blank_env_var_falls_back_to_the_default_order(self):
        with mock.patch.dict(os.environ, {"FSA_EMBEDDING_MODEL": "   "}):
            self.assertEqual(er._model_priority(), er.DEFAULT_MODEL_PRIORITY)

    def test_unknown_model_is_tried_first_then_known_ones(self):
        with mock.patch.dict(os.environ, {"FSA_EMBEDDING_MODEL": "some/other-model"}):
            order = er._model_priority()
        self.assertEqual(order[0], "some/other-model")
        self.assertEqual(order[1:], er.DEFAULT_MODEL_PRIORITY)


class TestCalibrateMapping(unittest.TestCase):
    """Exercise calibrate() against injected calibration state."""

    def setUp(self):
        self._saved = (er._CALIBRATION, er._CALIBRATION_LOADED)

    def tearDown(self):
        er._CALIBRATION, er._CALIBRATION_LOADED = self._saved

    def _use(self, calibration):
        er._CALIBRATION = calibration
        er._CALIBRATION_LOADED = True   # stop _load_calibration touching the model

    def test_fitted_logistic_differs_from_the_linear_default(self):
        # Guards against a regression that "works" but quietly reverts to linear:
        # at cosine 0.70 the fitted curve gives ~0.71 and linear gives ~0.48.
        cos = 0.70
        self._use({"type": "logistic", "a": 7.3956, "b": -4.2813})
        fitted = er.calibrate(cos)
        self._use(None)
        linear = er.calibrate(cos)
        self.assertAlmostEqual(fitted, 0.710, places=2)
        self.assertAlmostEqual(linear, 0.476, places=2)
        self.assertGreater(abs(fitted - linear), 0.2)

    def test_calibrate_is_monotonic_and_bounded(self):
        self._use({"type": "logistic", "a": 7.3956, "b": -4.2813})
        scores = [er.calibrate(c) for c in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)]
        self.assertEqual(scores, sorted(scores))
        self.assertTrue(all(0.0 <= s <= 1.0 for s in scores))

    def test_linear_default_is_clamped_to_the_unit_interval(self):
        self._use(None)
        self.assertEqual(er.calibrate(0.10), 0.0)
        self.assertEqual(er.calibrate(0.99), 1.0)

    def test_text_calibration_uses_its_own_narrower_band(self):
        # Text->image cosines live in a lower band than image->image, so they
        # must not share the image mapping.
        self.assertEqual(er.calibrate_text(er.TXT_SIM_FLOOR), 0.0)
        self.assertEqual(er.calibrate_text(er.TXT_SIM_CEIL), 1.0)
        self.assertLess(er.TXT_SIM_CEIL, er.SIM_FLOOR)


class TestCalibrationStatusReporting(unittest.TestCase):
    def setUp(self):
        self._saved = (er._CALIBRATION, er._CALIBRATION_LOADED, er._ACTIVE_MODEL_ID)

    def tearDown(self):
        er._CALIBRATION, er._CALIBRATION_LOADED, er._ACTIVE_MODEL_ID = self._saved

    def test_status_names_the_fallback_when_no_calibration_is_active(self):
        er._CALIBRATION, er._CALIBRATION_LOADED = None, True
        er._ACTIVE_MODEL_ID = er.FASHION_CLIP_ID
        with mock.patch.object(er, "_load_model", lambda: None):
            status = er.calibration_status()
        # Provenance in benchmark results depends on this prefix.
        self.assertTrue(status.startswith("linear-default"), status)
        self.assertIn("REJECTED", status)

    def test_status_reports_the_fitted_curve_when_active(self):
        er._CALIBRATION = {"type": "logistic", "a": 7.3956, "b": -4.2813,
                           "model": er.FASHION_CLIP_ID}
        er._CALIBRATION_LOADED = True
        er._ACTIVE_MODEL_ID = er.FASHION_CLIP_ID
        with mock.patch.object(er, "_load_model", lambda: None):
            status = er.calibration_status()
        self.assertTrue(status.startswith("fitted-logistic"), status)
        self.assertIn(er.FASHION_CLIP_ID, status)


if __name__ == "__main__":
    unittest.main()
