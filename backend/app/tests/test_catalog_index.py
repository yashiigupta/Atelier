"""
Tests for the persisted visual catalog index.

This became load-bearing when the index was first actually built (1,076 products)
and had no tests at all. It stores an L2-normalized embedding per product plus
row-aligned metadata, so almost every failure mode here is a SILENT one: vectors
and metadata drifting out of alignment returns the wrong product for a correct
match, and there is nothing in the output to say so.

Two backends share one on-disk format (FAISS when installed, a NumPy cosine scan
otherwise), so the tests exercise whichever is present and assert the contract
rather than the implementation.
"""

import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from app.tools.search.visual.catalog_index import (
    EMB_FILE, MANIFEST_FILE, META_FILE, CatalogIndex, _faiss,
)


def _meta(n, **extra):
    m = {"title": f"Product {n}", "brand": "B", "price": 100.0 * n,
         "url": f"https://m.test/p/{n}", "image_url": f"https://i.test/{n}.jpg",
         "marketplace": "Myntra", "availability": True}
    m.update(extra)
    return m


class _IndexTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="catidx-")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)

    def _built(self, vectors, metas=None, model_id="test/model"):
        ix = CatalogIndex(model_id=model_id)
        ix.add(vectors, metas or [_meta(i) for i in range(len(vectors))])
        return ix


class TestAdd(_IndexTest):
    def test_vectors_are_l2_normalized_on_add(self):
        # Cosine == inner product ONLY on normalized vectors. Skipping this makes
        # every similarity scale with vector magnitude instead of direction.
        ix = self._built([[3.0, 4.0], [0.0, 5.0]])
        norms = np.linalg.norm(ix._vectors, axis=1)
        np.testing.assert_allclose(norms, [1.0, 1.0], atol=1e-6)

    def test_dim_is_inferred_from_the_first_batch(self):
        ix = CatalogIndex()
        ix.add([[1.0, 0.0, 0.0]], [_meta(0)])
        self.assertEqual(ix.dim, 3)

    def test_mismatched_dim_is_rejected_with_a_useful_message(self):
        # np.vstack would raise ValueError anyway, so asserting only the type
        # passes even if our own check is deleted. Assert the MESSAGE, which is
        # the part that tells an operator they mixed two embedding models.
        ix = self._built([[1.0, 0.0]])
        with self.assertRaises(ValueError) as ctx:
            ix.add([[1.0, 0.0, 0.0]], [_meta(9)])
        # Assert OUR phrasing specifically. numpy's vstack error also mentions
        # "2", "3" and "dimension", so looser assertions pass even when our own
        # check is deleted — which is exactly what mutation testing revealed.
        self.assertEqual(str(ctx.exception), "vector dim 3 != index dim 2")

    def test_batches_accumulate(self):
        ix = self._built([[1.0, 0.0]])
        ix.add([[0.0, 1.0]], [_meta(1)])
        self.assertEqual(ix.count(), 2)
        self.assertEqual(ix._vectors.shape, (2, 2))

    def test_adding_nothing_is_a_no_op(self):
        ix = self._built([[1.0, 0.0]])
        ix.add([], [])
        self.assertEqual(ix.count(), 1)

    def test_zero_vector_does_not_divide_by_zero(self):
        ix = self._built([[0.0, 0.0], [1.0, 0.0]])
        self.assertTrue(np.isfinite(ix._vectors).all())

    def test_count_tracks_metadata(self):
        self.assertEqual(CatalogIndex().count(), 0)
        self.assertEqual(self._built([[1.0, 0.0]] * 3).count(), 3)


class TestSearch(_IndexTest):
    def test_nearest_neighbour_is_returned_first(self):
        ix = self._built([[1.0, 0.0], [0.0, 1.0], [0.7071, 0.7071]])
        hits = ix.search([1.0, 0.0], k=3)
        self.assertEqual(hits[0][0], 0)
        self.assertAlmostEqual(hits[0][1], 1.0, places=4)

    def test_results_are_ordered_by_descending_similarity(self):
        ix = self._built([[1.0, 0.0], [0.9, 0.436], [0.0, 1.0]])
        sims = [s for _, s in ix.search([1.0, 0.0], k=3)]
        self.assertEqual(sims, sorted(sims, reverse=True))

    def test_similarity_is_cosine_not_magnitude(self):
        # A long vector pointing the wrong way must not beat a short vector
        # pointing the right way.
        ix = self._built([[100.0, 0.0], [0.0, 1.0]])
        hits = ix.search([0.0, 50.0], k=2)
        self.assertEqual(hits[0][0], 1)

    def test_query_vector_is_normalized_too(self):
        ix = self._built([[1.0, 0.0]])
        self.assertAlmostEqual(ix.search([5.0, 0.0], k=1)[0][1], 1.0, places=4)

    def test_k_larger_than_the_index_is_clamped(self):
        ix = self._built([[1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(len(ix.search([1.0, 0.0], k=100)), 2)

    def test_empty_index_returns_no_hits_rather_than_raising(self):
        # The worker calls this on every search; an exception here would take the
        # whole retrieval down.
        self.assertEqual(CatalogIndex(dim=2).search([1.0, 0.0]), [])

    def test_row_indices_map_back_to_the_right_metadata(self):
        # The alignment invariant. If vectors and metadata drift apart, a correct
        # match returns the WRONG product and nothing reports it.
        metas = [_meta(i) for i in range(5)]
        ix = self._built([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [-1.0, 0.0], [0.2, 0.9]],
                         metas)
        for row, _ in ix.search([1.0, 0.0], k=5):
            self.assertEqual(ix.meta_at(row)["url"], metas[row]["url"])

    def test_search_after_a_later_add_sees_the_new_rows(self):
        # add() invalidates the cached FAISS index; forgetting that would make
        # newly indexed products permanently unsearchable.
        ix = self._built([[1.0, 0.0]])
        ix.search([1.0, 0.0], k=1)          # builds the backend
        ix.add([[0.0, 1.0]], [_meta(99)])
        hits = ix.search([0.0, 1.0], k=2)
        self.assertEqual(ix.meta_at(hits[0][0])["url"], _meta(99)["url"])


class TestExistingUrls(_IndexTest):
    def test_urls_are_canonicalised_for_dedupe(self):
        # Marketplace URLs carry per-fetch tracking params, so an incremental
        # refresh keyed on the raw URL would re-add every product every run.
        ix = self._built(
            [[1.0, 0.0], [0.0, 1.0]],
            [_meta(0, url="https://m.test/p/1?ssid=abc"),
             _meta(1, url="https://m.test/p/2")])
        self.assertEqual(ix.existing_urls(),
                         {"https://m.test/p/1", "https://m.test/p/2"})

    def test_products_without_a_url_are_skipped(self):
        ix = self._built([[1.0, 0.0]], [_meta(0, url="")])
        self.assertEqual(ix.existing_urls(), set())


class TestPersistence(_IndexTest):
    def test_round_trip_preserves_vectors_metadata_and_model(self):
        ix = self._built([[1.0, 0.0], [0.0, 1.0]], model_id="patrick/fashion-clip")
        ix.save(self.dir)
        loaded = CatalogIndex.load(self.dir)
        self.assertEqual(loaded.count(), 2)
        self.assertEqual(loaded.model_id, "patrick/fashion-clip")
        self.assertEqual(loaded.dim, 2)
        np.testing.assert_allclose(loaded._vectors, ix._vectors, atol=1e-6)

    def test_search_results_survive_a_round_trip(self):
        ix = self._built([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
        ix.save(self.dir)
        loaded = CatalogIndex.load(self.dir)
        self.assertEqual([h[0] for h in ix.search([1.0, 0.0], k=3)],
                         [h[0] for h in loaded.search([1.0, 0.0], k=3)])

    def test_all_three_files_are_written(self):
        self._built([[1.0, 0.0]]).save(self.dir)
        for name in (EMB_FILE, META_FILE, MANIFEST_FILE):
            self.assertTrue(os.path.exists(os.path.join(self.dir, name)), name)

    def test_manifest_records_what_a_reader_needs(self):
        self._built([[1.0, 0.0]] * 4, model_id="m/x").save(self.dir)
        man = CatalogIndex.manifest(self.dir)
        self.assertEqual(man["model_id"], "m/x")
        self.assertEqual(man["count"], 4)
        self.assertEqual(man["dim"], 2)
        self.assertIn(man["backend"], ("faiss", "numpy"))
        self.assertTrue(man["built_at"].endswith("Z"))

    def test_metadata_is_one_json_object_per_line(self):
        # jsonl, not a JSON array — a whole-file json.load() would fail, which is
        # exactly the mistake that is easy to make when reading it back.
        self._built([[1.0, 0.0], [0.0, 1.0]]).save(self.dir)
        with open(os.path.join(self.dir, META_FILE)) as f:
            lines = [ln for ln in f if ln.strip()]
        self.assertEqual(len(lines), 2)
        for ln in lines:
            json.loads(ln)

    def test_non_ascii_metadata_survives(self):
        ix = self._built([[1.0, 0.0]], [_meta(0, title="Kurta ₹1,299 — ओम")])
        ix.save(self.dir)
        self.assertEqual(CatalogIndex.load(self.dir).meta_at(0)["title"],
                         "Kurta ₹1,299 — ओम")

    def test_saving_an_empty_index_is_refused(self):
        # Silently writing an empty index would make the source report "enabled"
        # with nothing in it.
        with self.assertRaises(ValueError):
            CatalogIndex(model_id="m").save(self.dir)

    def test_save_creates_the_directory(self):
        nested = os.path.join(self.dir, "a", "b")
        self._built([[1.0, 0.0]]).save(nested)
        self.assertTrue(os.path.exists(os.path.join(nested, EMB_FILE)))

    def test_load_returns_none_when_there_is_no_index(self):
        self.assertIsNone(CatalogIndex.load(self.dir))
        self.assertIsNone(CatalogIndex.load(os.path.join(self.dir, "nope")))

    def test_load_returns_none_if_only_one_file_is_present(self):
        np.save(os.path.join(self.dir, EMB_FILE), np.zeros((1, 2), dtype=np.float32))
        self.assertIsNone(CatalogIndex.load(self.dir))

    def test_misaligned_vectors_and_metadata_raise(self):
        # THE corruption that matters: silently loading it returns the wrong
        # product for every correct match.
        self._built([[1.0, 0.0], [0.0, 1.0]]).save(self.dir)
        with open(os.path.join(self.dir, META_FILE), "a") as f:
            f.write(json.dumps(_meta(99)) + "\n")
        with self.assertRaises(ValueError) as ctx:
            CatalogIndex.load(self.dir)
        self.assertIn("corrupt", str(ctx.exception))

    def test_a_corrupt_manifest_does_not_block_loading(self):
        # The manifest is advisory; the vectors and metadata are the data.
        self._built([[1.0, 0.0]]).save(self.dir)
        with open(os.path.join(self.dir, MANIFEST_FILE), "w") as f:
            f.write("{not json")
        loaded = CatalogIndex.load(self.dir)
        self.assertIsNotNone(loaded)
        self.assertIsNone(loaded.model_id)

    def test_dim_is_taken_from_the_vectors_not_the_manifest(self):
        # If they disagree the vectors win — the manifest can go stale, the array
        # cannot.
        self._built([[1.0, 0.0]]).save(self.dir)
        man_path = os.path.join(self.dir, MANIFEST_FILE)
        with open(man_path) as f:
            man = json.load(f)
        man["dim"] = 999
        with open(man_path, "w") as f:
            json.dump(man, f)
        self.assertEqual(CatalogIndex.load(self.dir).dim, 2)

    def test_manifest_helper_returns_none_when_absent_or_broken(self):
        self.assertIsNone(CatalogIndex.manifest(self.dir))
        os.makedirs(self.dir, exist_ok=True)
        with open(os.path.join(self.dir, MANIFEST_FILE), "w") as f:
            f.write("{oops")
        self.assertIsNone(CatalogIndex.manifest(self.dir))

    def test_vectors_are_stored_as_float32(self):
        # float64 would double the file size for no accuracy benefit at these
        # magnitudes.
        self._built([[1.0, 0.0]]).save(self.dir)
        self.assertEqual(np.load(os.path.join(self.dir, EMB_FILE)).dtype,
                         np.dtype("float32"))


class TestBackendParity(_IndexTest):
    """One on-disk format, two backends. The format must not depend on which is
    installed, so an index built with faiss present still loads without it."""

    def test_numpy_fallback_produces_the_same_ranking_as_faiss(self):
        vectors = [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 1.0, 0.0],
                   [0.0, 0.0, 1.0], [0.7, 0.7, 0.0]]
        ix = self._built(vectors)
        query = [0.95, 0.05, 0.0]

        # Force the NumPy path regardless of what is installed.
        numpy_hits = None
        original = ix._faiss_index
        ix._faiss_index = None
        import app.tools.search.visual.catalog_index as ci
        real = ci._faiss
        ci._faiss = lambda: None
        try:
            numpy_hits = ix.search(query, k=5)
        finally:
            ci._faiss = real
            ix._faiss_index = original

        # Independently computed expectation.
        mat = CatalogIndex._normalize(np.asarray(vectors, dtype=np.float32))
        q = CatalogIndex._normalize(np.asarray([query], dtype=np.float32))[0]
        expected = list(np.argsort(-(mat @ q))[:5])
        self.assertEqual([h[0] for h in numpy_hits], [int(i) for i in expected])

    def test_manifest_names_the_backend_actually_used(self):
        self._built([[1.0, 0.0]]).save(self.dir)
        expected = "faiss" if _faiss() is not None else "numpy"
        self.assertEqual(CatalogIndex.manifest(self.dir)["backend"], expected)


class _FakeFlatIP:
    """Minimal stand-in for faiss.IndexFlatIP, including its -1 padding when k
    exceeds the number of indexed vectors."""

    def __init__(self, dim):
        self.dim = dim
        self.vecs = None

    def add(self, mat):
        self.vecs = mat if self.vecs is None else np.vstack([self.vecs, mat])

    def search(self, q, k):
        sims = self.vecs @ q[0]
        order = list(np.argsort(-sims)[:k])
        pad = k - len(order)
        idxs = [int(i) for i in order] + [-1] * pad
        vals = [float(sims[i]) for i in order] + [0.0] * pad
        return np.array([vals]), np.array([idxs])


class TestFaissPath(_IndexTest):
    """The FAISS branch, exercised with a stub so it is covered on machines
    without faiss installed — which is the default here, so this code path would
    otherwise never run in CI."""

    def setUp(self):
        super().setUp()
        import app.tools.search.visual.catalog_index as ci
        from types import SimpleNamespace
        fake = SimpleNamespace(IndexFlatIP=_FakeFlatIP)
        p = mock.patch.object(ci, "_faiss", lambda: fake)
        p.start()
        self.addCleanup(p.stop)

    def test_the_faiss_backend_is_used_when_available(self):
        ix = self._built([[1.0, 0.0], [0.0, 1.0]])
        ix.search([1.0, 0.0], k=2)
        self.assertIsInstance(ix._faiss_index, _FakeFlatIP)

    def test_padding_indices_are_filtered_out(self):
        # faiss pads with -1 when k > ntotal; passing those through would index
        # meta_at(-1) and silently return the LAST product as a match.
        ix = self._built([[1.0, 0.0], [0.0, 1.0]])
        ix._faiss_index = None
        hits = ix.search([1.0, 0.0], k=2)
        self.assertTrue(all(i >= 0 for i, _ in hits))
        self.assertEqual(len(hits), 2)

    def test_adding_rows_rebuilds_the_backend(self):
        # Without invalidation the cached index is reused and newly added products
        # are permanently unsearchable — invisible unless the faiss path is tested.
        ix = self._built([[1.0, 0.0]])
        ix.search([1.0, 0.0], k=1)
        first = ix._faiss_index
        ix.add([[0.0, 1.0]], [_meta(99)])
        self.assertIsNone(ix._faiss_index, "add() must invalidate the cached index")
        hits = ix.search([0.0, 1.0], k=2)
        self.assertIsNot(ix._faiss_index, first)
        self.assertEqual(ix.meta_at(hits[0][0])["url"], _meta(99)["url"])

    def test_ranking_matches_the_numpy_path(self):
        vectors = [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 1.0, 0.0], [0.7, 0.7, 0.0]]
        query = [0.95, 0.05, 0.0]
        faiss_order = [h[0] for h in self._built(vectors).search(query, k=4)]

        import app.tools.search.visual.catalog_index as ci
        with mock.patch.object(ci, "_faiss", lambda: None):
            numpy_order = [h[0] for h in self._built(vectors).search(query, k=4)]
        self.assertEqual(faiss_order, numpy_order)


class TestZeroRowIndex(_IndexTest):
    """An index directory that exists but holds no products. save() refuses to
    create one, but a hand-made or truncated directory can look like this."""

    def _write_zero_rows(self, dim=2):
        np.save(os.path.join(self.dir, EMB_FILE),
                np.zeros((0, dim), dtype=np.float32))
        open(os.path.join(self.dir, META_FILE), "w").close()
        with open(os.path.join(self.dir, MANIFEST_FILE), "w") as f:
            json.dump({"model_id": "m", "dim": dim, "count": 0,
                       "backend": "numpy", "built_at": "2026-01-01T00:00:00Z"}, f)

    def test_it_loads_but_reports_zero(self):
        self._write_zero_rows()
        loaded = CatalogIndex.load(self.dir)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.count(), 0)

    def test_searching_it_returns_nothing_rather_than_raising(self):
        self._write_zero_rows()
        self.assertEqual(CatalogIndex.load(self.dir).search([1.0, 0.0], k=5), [])


class TestRealisticScale(_IndexTest):
    """A shape resembling the index that actually shipped (1,076 x 512)."""

    def test_a_thousand_products_round_trip_and_search_correctly(self):
        rng = np.random.default_rng(20260730)   # seeded: no flaky ordering
        vectors = rng.normal(size=(1000, 512)).astype(np.float32)
        metas = [_meta(i) for i in range(1000)]
        ix = CatalogIndex(model_id="patrick/fashion-clip")
        ix.add(vectors.tolist(), metas)
        ix.save(self.dir)

        loaded = CatalogIndex.load(self.dir)
        self.assertEqual(loaded.count(), 1000)
        self.assertEqual(loaded.dim, 512)

        # Querying with an indexed vector must return that exact product first.
        target = 617
        hits = loaded.search(vectors[target].tolist(), k=5)
        self.assertEqual(hits[0][0], target)
        self.assertAlmostEqual(hits[0][1], 1.0, places=3)
        self.assertEqual(loaded.meta_at(hits[0][0])["url"], metas[target]["url"])


if __name__ == "__main__":
    unittest.main()
