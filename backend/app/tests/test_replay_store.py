"""
Tests for app/tools/search/replay_store.py and the worker's use of it.

The property that matters is reproducibility: a replayed run must see exactly
what the recorded run saw, and must never touch the network to fill a gap — a
gap is counted instead. The second half drives the real worker methods with a
fake scraper and a fake HTTP client, because "the scraper was NOT called" is
only observable at the call site.

Every test points the store at a temp directory and resets the singleton.
"""

import asyncio
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from app.planner import worker as worker_mod
from app.planner.worker import MIN_IMAGE_BYTES, RetrievalWorker
from app.schemas.fashion import ClothingItem, Product
from app.tools.search import replay_store as rs
from app.tools.search.replay_store import ReplayStore


def _product(n, marketplace="Myntra"):
    return Product(title=f"Brown Top {n}", brand="B", price=100.0 + n,
                   url=f"https://shop/{n}", image_url=f"https://img/{n}.jpg",
                   marketplace=marketplace)


class _ReplayTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="fsa-replay-test-")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        env = mock.patch.dict(os.environ, {"FSA_REPLAY_DIR": self.dir,
                                           "FSA_REPLAY": "off", "FSA_TRACE": "0"})
        env.start()
        self.addCleanup(env.stop)
        rs.reset_replay_store()
        self.addCleanup(rs.reset_replay_store)

    def set_mode(self, mode):
        os.environ["FSA_REPLAY"] = mode   # restored by patch.dict on cleanup


class TestReplayStore(_ReplayTest):
    def test_mode_parsing(self):
        for raw, want in [("off", "off"), ("RECORD", "record"), (" replay ", "replay"),
                          ("", "off"), ("bogus", "off")]:
            self.set_mode(raw)
            self.assertEqual(rs.replay_mode(), want, raw)

    def test_products_round_trip_after_reload_in_order(self):
        products = [_product(1), _product(2), _product(3)]
        ReplayStore(self.dir).put_products("Myntra", "brown top", products)
        got = ReplayStore(self.dir).get_products("Myntra", "brown top")
        self.assertEqual([p.model_dump() for p in got], [p.model_dump() for p in products])

    def test_query_is_normalized(self):
        store = ReplayStore(self.dir)
        store.put_products("Myntra", "Brown   TOP ", [_product(1)])
        self.assertEqual(len(ReplayStore(self.dir).get_products("Myntra", "brown top")), 1)

    def test_keys_are_per_marketplace(self):
        store = ReplayStore(self.dir)
        store.put_products("Myntra", "q", [_product(1)])
        self.assertIsNone(store.get_products("Amazon", "q"))

    def test_stored_empty_result_is_a_hit(self):
        ReplayStore(self.dir).put_products("Myntra", "q", [])
        store = ReplayStore(self.dir)
        self.assertEqual(store.get_products("Myntra", "q"), [])
        self.assertIsNone(store.get_products("Myntra", "never stored"))

    def test_later_line_wins_and_corrupt_line_is_skipped(self):
        ReplayStore(self.dir).put_products("Myntra", "q", [_product(1)])
        with open(os.path.join(self.dir, "scrapes.jsonl"), "a") as fh:
            fh.write("{not json\n")
        ReplayStore(self.dir).put_products("Myntra", "q", [_product(2)])
        got = ReplayStore(self.dir).get_products("Myntra", "q")
        self.assertEqual([p.title for p in got], ["Brown Top 2"])

    def test_image_round_trip_and_miss(self):
        ReplayStore(self.dir).put_image("https://img/1.jpg", b"jpeg-bytes")
        store = ReplayStore(self.dir)
        self.assertEqual(store.get_image("https://img/1.jpg"), b"jpeg-bytes")
        self.assertIsNone(store.get_image("https://img/2.jpg"))

    def test_root_pointing_at_a_file_never_raises(self):
        path = os.path.join(self.dir, "a-file")
        open(path, "w").close()
        store = ReplayStore(path)
        self.assertIsNone(store.get_products("Myntra", "q"))
        self.assertFalse(store.put_products("Myntra", "q", [_product(1)]))
        self.assertFalse(store.put_image("https://img/1.jpg", b"x"))
        self.assertIsNone(store.get_image("https://img/1.jpg"))
        self.assertIsNone(store.stats()["scrapes_sha256"])

    def test_stats_fingerprint_the_recording(self):
        store = rs.get_replay_store()
        self.assertIsNone(store.stats()["scrapes_sha256"])
        store.put_products("Myntra", "q", [_product(1)])
        s = store.stats()
        self.assertEqual((s["mode"], s["dir"]), ("off", self.dir))
        self.assertEqual(len(s["scrapes_sha256"]), 64)


# --------------------------------------------------------------------------- #
# The worker
# --------------------------------------------------------------------------- #

class _FakeScraper:
    def __init__(self, products):
        self.products = products
        self.calls = 0

    async def search(self, query, category, color):
        self.calls += 1
        return list(self.products)


def _worker(scrapers):
    w = RetrievalWorker(item_id=1, crop_bytes=None,
                        query_item=ClothingItem(id=1, category="Top", color="Brown"))
    w.scrapers = scrapers
    return w


class TestWorkerReplay(_ReplayTest):
    def gather(self, scrapers, query="brown top"):
        w = _worker(scrapers)
        return w, asyncio.run(w.gather_candidates(query))

    def test_record_then_replay_returns_identical_products(self):
        self.set_mode("record")
        _, recorded = self.gather({"Myntra": _FakeScraper([_product(1), _product(2)]),
                                   "Amazon": _FakeScraper([])})

        self.set_mode("replay")
        rs.reset_replay_store()   # read back from disk, not from memory
        scrapers = {"Myntra": _FakeScraper([_product(9)]), "Amazon": _FakeScraper([_product(9)])}
        w, replayed = self.gather(scrapers)

        self.assertEqual([p.model_dump() for p in replayed],
                         [p.model_dump() for p in recorded])
        self.assertEqual([s.calls for s in scrapers.values()], [0, 0])
        self.assertEqual(w.replay_misses, 0, "a stored empty result is a hit")

    def test_stored_empty_is_rescraped_in_record_but_served_in_replay(self):
        # Scrapers return [] when blocked, so record mode must retry an empty
        # result rather than freeze it; replay still serves it as [].
        rs.get_replay_store().put_products("Myntra", "brown top", [])

        self.set_mode("replay")
        scraper = _FakeScraper([_product(1)])
        w, got = self.gather({"Myntra": scraper})
        self.assertEqual((got, scraper.calls, w.replay_misses), ([], 0, 0))

        self.set_mode("record")
        _, got = self.gather({"Myntra": scraper})
        self.assertEqual((len(got), scraper.calls), (1, 1))
        self.assertEqual(len(ReplayStore(self.dir).get_products("Myntra", "brown top")), 1)

    def test_replay_miss_returns_nothing_and_never_scrapes(self):
        self.set_mode("replay")
        scrapers = {"Myntra": _FakeScraper([_product(1)]), "Amazon": _FakeScraper([_product(2)])}
        w, got = self.gather(scrapers)
        self.assertEqual(got, [])
        self.assertEqual(w.replay_misses, 2)
        self.assertEqual([s.calls for s in scrapers.values()], [0, 0])

    def test_off_mode_creates_no_files(self):
        self.gather({"Myntra": _FakeScraper([_product(1)])})
        self.assertEqual(os.listdir(self.dir), [])

    def test_fetch_image_bytes_record_then_replay(self):
        image = b"x" * (MIN_IMAGE_BYTES + 1)
        gets = []

        class FakeHttp:
            def __init__(self, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def get(self, url):
                gets.append(url)
                return SimpleNamespace(status_code=200, content=image)

        with mock.patch.object(worker_mod.httpx, "AsyncClient", FakeHttp):
            self.set_mode("record")
            got = asyncio.run(_worker({}).fetch_image_bytes("https://img/1.jpg"))
            self.assertEqual((got, len(gets)), (image, 1))

            self.set_mode("replay")
            got = asyncio.run(_worker({}).fetch_image_bytes("https://img/1.jpg"))
            self.assertEqual((got, len(gets)), (image, 1), "replay hit must not download")

            got = asyncio.run(_worker({}).fetch_image_bytes("https://img/2.jpg"))
            self.assertEqual((got, len(gets)), (None, 1), "replay miss must not download")


if __name__ == "__main__":
    unittest.main()
