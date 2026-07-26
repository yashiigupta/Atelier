"""
Tests for IndexVisualSource — image-first retrieval over our own catalog index.

This is the seam between the built index and the retrieval pipeline, and it went
load-bearing when the index shipped (1,076 products) with no tests at all.

Writing these found a real defect, now fixed and pinned below: the
model-consistency guard was FAIL-OPEN. It read

    if self._index.model_id and active and self._index.model_id != active:

so an index that recorded no model_id skipped the check entirely and was queried
with whatever model happened to be active. Cosine similarity across two different
embedding spaces is meaningless, and the result carries 35% of the FARS weight —
so a mismatch does not degrade the ranking, it randomises it while still
reporting a confident-looking percentage.

That is the SAME defect class that silently disabled the visual calibration (a
missing "model" key made its guard fall through), except inverted into the more
dangerous direction: the calibration rejected an unstamped file, this accepted
one.

The embedding model is stubbed throughout — these tests are about the guard, the
caching and the metadata mapping, not about torch.
"""

import asyncio
import os
import shutil
import tempfile
import unittest
from unittest import mock

from app.schemas.fashion import ClothingItem
from app.tools.search.visual import index_source as isrc
from app.tools.search.visual.catalog_index import CatalogIndex


def _run(coro):
    return asyncio.run(coro)


ITEM = ClothingItem(id=1, category="Kurta Set", color="Blue", confidence=1.0)


def _meta(n, **extra):
    m = {"title": f"Product {n}", "brand": "Brand", "price": 100.0 * (n + 1),
         "url": f"https://m.test/p/{n}", "image_url": f"https://i.test/{n}.jpg",
         "marketplace": "Myntra", "availability": True}
    m.update(extra)
    return m


class _SourceTest(unittest.TestCase):
    """Builds a real on-disk index and stubs the embedding model."""

    MODEL = "patrick/fashion-clip"

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="idxsrc-")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        # Module-level caches must not leak between tests.
        self.addCleanup(isrc.set_enabled, None)
        isrc.set_enabled(None)

    def _write_index(self, model_id=MODEL, vectors=None, metas=None):
        vectors = vectors or [[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]]
        metas = metas if metas is not None else [_meta(i) for i in range(len(vectors))]
        ix = CatalogIndex(model_id=model_id)
        ix.add(vectors, metas)
        ix.save(self.dir)
        return ix

    def _stub_model(self, active=MODEL, vector=(1.0, 0.0)):
        """Patch the embedding ranker: no torch, no weights."""
        p1 = mock.patch.object(isrc.embedding_ranker, "active_model_id",
                               lambda: active)
        p1.start()
        self.addCleanup(p1.stop)

        async def embed(_bytes):
            return list(vector) if vector is not None else None

        p2 = mock.patch.object(isrc.embedding_ranker, "embed_image", embed)
        p2.start()
        self.addCleanup(p2.stop)

    def _source(self):
        return isrc.IndexVisualSource(index_dir=self.dir)


# --------------------------------------------------------------------------- #

class TestAvailability(_SourceTest):
    def test_available_when_a_populated_index_exists(self):
        self._write_index()
        self.assertTrue(self._source().is_available())

    def test_unavailable_with_no_index_and_the_reason_is_recorded(self):
        src = self._source()
        self.assertFalse(src.is_available())
        self.assertIn("no index", src._disabled_reason)

    def test_a_corrupt_index_disables_rather_than_raising(self):
        # The worker calls this on every search; an exception here would take the
        # whole retrieval down instead of just losing one candidate source.
        self._write_index()
        with open(os.path.join(self.dir, "meta.jsonl"), "a") as f:
            f.write('{"url": "extra", "image_url": "x"}\n')   # misaligns the rows
        src = self._source()
        self.assertFalse(src.is_available())
        self.assertIn("load failed", src._disabled_reason)

    def test_the_index_is_loaded_only_once(self):
        # Stubbed: without this, search_by_image reaches the real
        # active_model_id() and loads model weights, turning a millisecond unit
        # test into a ten-second one.
        self._write_index()
        self._stub_model()
        src = self._source()
        with mock.patch.object(CatalogIndex, "load",
                               wraps=CatalogIndex.load) as load:
            src.is_available()
            src.is_available()
            _run(src.search_by_image(b"crop", ITEM))
        self.assertLessEqual(load.call_count, 1)


class TestModelConsistencyGuard(_SourceTest):
    """The defect. Cross-model cosines are meaningless, so the guard must fail
    CLOSED — refusing to answer beats answering with noise weighted at 35%."""

    def test_matching_model_is_used(self):
        self._write_index(model_id=self.MODEL)
        self._stub_model(active=self.MODEL)
        self.assertTrue(_run(self._source().search_by_image(b"crop", ITEM)))

    def test_mismatched_model_is_refused(self):
        self._write_index(model_id="Marqo/marqo-fashionSigLIP")
        self._stub_model(active=self.MODEL)
        self.assertEqual(_run(self._source().search_by_image(b"crop", ITEM)), [])

    def test_an_index_that_does_not_record_its_model_is_refused(self):
        # THE regression. This used to return products: a falsy model_id made the
        # comparison short-circuit and the guard never ran.
        self._write_index(model_id=None)
        self._stub_model(active="some/other-model")
        self.assertEqual(_run(self._source().search_by_image(b"crop", ITEM)), [],
                         "an unverifiable index must not be queried")

    def test_an_unstamped_index_is_refused_even_when_nothing_is_active(self):
        # Two unknowns do not make a match.
        self._write_index(model_id=None)
        self._stub_model(active=None)
        self.assertEqual(_run(self._source().search_by_image(b"crop", ITEM)), [])

    def test_refusal_is_logged_with_the_remedy(self):
        self._write_index(model_id=None)
        self._stub_model(active="x/y")
        with self.assertLogs("app.tools.search.visual.index_source", "WARNING") as cm:
            _run(self._source().search_by_image(b"crop", ITEM))
        joined = " ".join(cm.output)
        self.assertIn("build_index.py", joined,
                      "the warning should say how to fix it")


class TestSearchByImage(_SourceTest):
    def test_returns_products_ordered_by_visual_similarity(self):
        self._write_index(vectors=[[0.0, 1.0], [1.0, 0.0], [0.7, 0.7]])
        self._stub_model(vector=(1.0, 0.0))
        products = _run(self._source().search_by_image(b"crop", ITEM))
        # Row 1 is the exact match, row 2 is closer than row 0.
        self.assertEqual([p.url for p in products],
                         ["https://m.test/p/1", "https://m.test/p/2",
                          "https://m.test/p/0"])

    def test_limit_is_respected(self):
        self._write_index(vectors=[[1.0, 0.0]] * 5,
                          metas=[_meta(i) for i in range(5)])
        self._stub_model()
        self.assertEqual(len(_run(self._source().search_by_image(b"c", ITEM, limit=2))), 2)

    def test_metadata_becomes_a_usable_product(self):
        self._write_index(vectors=[[1.0, 0.0]], metas=[_meta(0)])
        self._stub_model()
        p = _run(self._source().search_by_image(b"crop", ITEM))[0]
        self.assertEqual(p.title, "Product 0")
        self.assertEqual(p.price, 100.0)
        self.assertEqual(p.marketplace, "Myntra")
        self.assertTrue(p.availability)

    def test_products_without_a_url_or_image_are_dropped(self):
        # They cannot be shown or bought, and an imageless candidate cannot be
        # visually scored — which is the entire reason this source exists.
        self._write_index(
            vectors=[[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]],
            metas=[_meta(0), _meta(1, image_url=""), _meta(2, url="")])
        self._stub_model()
        products = _run(self._source().search_by_image(b"crop", ITEM))
        self.assertEqual([p.url for p in products], ["https://m.test/p/0"])

    def test_missing_fields_get_safe_defaults(self):
        self._write_index(vectors=[[1.0, 0.0]],
                          metas=[{"url": "https://m.test/p/x",
                                  "image_url": "https://i.test/x.jpg"}])
        self._stub_model()
        p = _run(self._source().search_by_image(b"crop", ITEM))[0]
        self.assertEqual(p.brand, "Seller")
        self.assertEqual(p.marketplace, "Catalog")
        self.assertEqual(p.price, 0.0)

    def test_unparseable_metadata_row_is_skipped_not_fatal(self):
        self._write_index(vectors=[[1.0, 0.0], [0.9, 0.1]],
                          metas=[_meta(0, price="not-a-number"), _meta(1)])
        self._stub_model()
        products = _run(self._source().search_by_image(b"crop", ITEM))
        self.assertEqual([p.url for p in products], ["https://m.test/p/1"])

    def test_no_crop_means_no_results(self):
        # Text-only searches have nothing to match against.
        self._write_index()
        self._stub_model()
        self.assertEqual(_run(self._source().search_by_image(b"", ITEM)), [])
        self.assertEqual(_run(self._source().search_by_image(None, ITEM)), [])

    def test_a_failed_embedding_yields_nothing_rather_than_raising(self):
        self._write_index()
        self._stub_model(vector=None)
        self.assertEqual(_run(self._source().search_by_image(b"crop", ITEM)), [])

    def test_absent_index_yields_nothing(self):
        self._stub_model()
        self.assertEqual(_run(self._source().search_by_image(b"crop", ITEM)), [])

    def test_the_crop_is_what_gets_embedded(self):
        self._write_index()
        seen = {}

        async def embed(b):
            seen["bytes"] = b
            return [1.0, 0.0]

        p1 = mock.patch.object(isrc.embedding_ranker, "active_model_id",
                               lambda: self.MODEL)
        p1.start(); self.addCleanup(p1.stop)
        p2 = mock.patch.object(isrc.embedding_ranker, "embed_image", embed)
        p2.start(); self.addCleanup(p2.stop)

        _run(self._source().search_by_image(b"the-crop-bytes", ITEM))
        self.assertEqual(seen["bytes"], b"the-crop-bytes")


class TestDefaultSourceGating(_SourceTest):
    """get_default_source() decides whether the whole feature is on. It caches,
    so the invalidation paths matter as much as the decision."""

    def setUp(self):
        super().setUp()
        # Redirect the module default in setUp, not per-test. get_default_source()
        # constructs IndexVisualSource() with no argument, so a test that forgot
        # to redirect it would silently exercise the REAL 1,076-product index on
        # disk — passing in isolation and failing in the suite, which is exactly
        # what happened before this moved here.
        self._patch_dir()

    def _patch_dir(self):
        p = mock.patch.object(isrc, "DEFAULT_INDEX_DIR", self.dir)
        p.start()
        self.addCleanup(p.stop)
        # IndexVisualSource defaults its argument at import time, so patch it too.
        orig = isrc.IndexVisualSource.__init__

        def init(self_, index_dir=self.dir):
            orig(self_, index_dir)

        p2 = mock.patch.object(isrc.IndexVisualSource, "__init__", init)
        p2.start()
        self.addCleanup(p2.stop)

    def test_enabled_when_an_index_exists(self):
        self._write_index()
        self.assertIsNotNone(isrc.get_default_source())

    def test_disabled_when_no_index_exists(self):
        self.assertIsNone(isrc.get_default_source())

    def test_env_var_disables_it(self):
        self._write_index()
        with mock.patch.dict(os.environ, {"FSA_DISABLE_INDEX": "1"}):
            isrc.reset_default_source()
            self.assertIsNone(isrc.get_default_source())

    def test_explicit_override_beats_the_env_var(self):
        # The benchmark's index-off/on A/B relies on this precedence.
        self._write_index()
        with mock.patch.dict(os.environ, {"FSA_DISABLE_INDEX": "1"}):
            isrc.set_enabled(True)
            self.assertIsNotNone(isrc.get_default_source())

    def test_override_false_disables_even_with_an_index(self):
        self._write_index()
        isrc.set_enabled(False)
        self.assertIsNone(isrc.get_default_source())

    def test_override_none_restores_env_behaviour(self):
        self._write_index()
        isrc.set_enabled(False)
        self.assertIsNone(isrc.get_default_source())
        isrc.set_enabled(None)
        self.assertIsNotNone(isrc.get_default_source())

    def test_the_decision_is_cached(self):
        self._write_index()
        first = isrc.get_default_source()
        self.assertIs(isrc.get_default_source(), first)

    def test_reset_picks_up_a_newly_built_index(self):
        # /api/index/refresh relies on this: a freshly built index must become
        # searchable without restarting the server.
        self.assertIsNone(isrc.get_default_source())
        self._write_index()
        self.assertIsNone(isrc.get_default_source(), "still cached as absent")
        isrc.reset_default_source()
        self.assertIsNotNone(isrc.get_default_source())

    def test_set_enabled_also_clears_the_cache(self):
        self.assertIsNone(isrc.get_default_source())
        self._write_index()
        isrc.set_enabled(True)
        self.assertIsNotNone(isrc.get_default_source())

    def test_an_empty_index_directory_counts_as_disabled(self):
        os.makedirs(self.dir, exist_ok=True)
        self.assertIsNone(isrc.get_default_source())

    def test_an_index_that_loads_but_holds_no_products_is_disabled(self):
        # Stronger than the directory case above: the files EXIST and load
        # cleanly, so `_index is not None`. Only the count check rejects it.
        # Without that check the source reports "enabled" and then contributes
        # nothing to every search, which looks like a ranking problem rather than
        # an empty index.
        import numpy as np
        from app.tools.search.visual.catalog_index import (
            EMB_FILE, MANIFEST_FILE, META_FILE)
        np.save(os.path.join(self.dir, EMB_FILE), np.zeros((0, 2), dtype=np.float32))
        open(os.path.join(self.dir, META_FILE), "w").close()
        with open(os.path.join(self.dir, MANIFEST_FILE), "w") as f:
            f.write('{"model_id": "m", "dim": 2, "count": 0}')

        src = self._source()
        self.assertFalse(src.is_available(), "zero products must not count as available")
        isrc.reset_default_source()
        self.assertIsNone(isrc.get_default_source())


class TestInterfaceContract(unittest.TestCase):
    def test_the_base_class_is_abstract_in_practice(self):
        # The interface exists so a hosted vector DB or an external visual-search
        # API can be swapped in; it must not silently return nothing.
        with self.assertRaises(NotImplementedError):
            _run(isrc.VisualRetrievalSource().search_by_image(b"c", ITEM))

    def test_the_implementation_is_named_for_logs_and_provenance(self):
        self.assertEqual(isrc.IndexVisualSource.name, "catalog-index")


if __name__ == "__main__":
    unittest.main()
