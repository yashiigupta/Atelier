"""
Tests for app/tools/vision/verdict_cache.py and the worker's use of it.

The correctness question for a cache like this is not "does it store things" but
"can it ever serve a verdict the model would not have produced for this input?".
A wrong reuse is invisible: it looks like a fast, confident score. So most of
these tests are about the KEY — every component of the model's input must move
the key, and nothing else may.

The second half drives worker.vlm_verify with a stubbed client that counts
requests, because the whole point of the cache is the request that does NOT
happen, and that is only observable at the call site.

Every test points the cache at a temp file and resets the module singleton, so
no test can read or write the developer's real accumulated cache.
"""

import asyncio
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from app.schemas.fashion import ClothingItem, Product
from app.tools.vision import verdict_cache as vc
from app.core.vlm_breaker import reset_vlm_breaker
from app.tools.vision.verdict_cache import VerdictCache, request_key


class _FakeClock:
    """Manually advanced clock, so a cooldown's expiry is asserted rather than
    waited out in real time."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


class _CacheTest(unittest.TestCase):
    """Isolates the cache file, the singleton and the env flags."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "verdicts.jsonl")
        self._env = {k: os.environ.get(k) for k in
                     ("FSA_VERDICT_CACHE", "FSA_VERDICT_CACHE_PATH",
                      "FSA_VLM_VERIFY_CHUNK")}
        os.environ["FSA_VERDICT_CACHE_PATH"] = self.path
        os.environ.pop("FSA_VERDICT_CACHE", None)
        os.environ.pop("FSA_VLM_VERIFY_CHUNK", None)
        vc.reset_verdict_cache()
        # The circuit breaker is process-wide by design (the quota is per
        # project, not per search), which makes it exactly the kind of global
        # state that silently couples tests: one test whose stub raises a quota
        # error trips it, and every later test then gets its request refused —
        # passing alone, failing as a suite.
        reset_vlm_breaker()
        self.addCleanup(self._restore)

    def _restore(self):
        for key, val in self._env.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val
        vc.reset_verdict_cache()
        reset_vlm_breaker()
        shutil.rmtree(self.dir, ignore_errors=True)

    def cache(self, **kw):
        kw.setdefault("path", self.path)
        kw.setdefault("enabled", True)
        return VerdictCache(**kw)

    def lines(self):
        with open(self.path, "r", encoding="utf-8") as fh:
            return [json.loads(l) for l in fh if l.strip()]


# --------------------------------------------------------------------------- #
# The key
# --------------------------------------------------------------------------- #

class TestRequestKey(unittest.TestCase):
    BASE = dict(model="m1", prompt="p1", crop_bytes=b"crop", image_bytes=[b"a", b"b"])

    def key(self, **over):
        return request_key(**{**self.BASE, **over})

    def test_identical_input_gives_the_same_key(self):
        self.assertEqual(self.key(), self.key())

    def test_the_model_id_is_part_of_the_key(self):
        """Different models score differently, so a verdict from one is not a
        verdict from another."""
        self.assertNotEqual(self.key(), self.key(model="m2"))

    def test_the_prompt_is_part_of_the_key(self):
        """This is what makes editing the prompt template invalidate old
        verdicts automatically, with no version constant to remember to bump."""
        self.assertNotEqual(self.key(), self.key(prompt="p2"))

    def test_the_crop_is_part_of_the_key(self):
        self.assertNotEqual(self.key(), self.key(crop_bytes=b"other"))

    def test_product_image_bytes_are_part_of_the_key(self):
        self.assertNotEqual(self.key(), self.key(image_bytes=[b"a", b"c"]))

    def test_reordering_the_products_changes_the_key(self):
        """Scores come back positionally, so order is part of the input."""
        self.assertNotEqual(self.key(), self.key(image_bytes=[b"b", b"a"]))

    def test_dropping_a_product_changes_the_key(self):
        """Batched scoring is relative: the same product judged against a
        different set is a different question."""
        self.assertNotEqual(self.key(), self.key(image_bytes=[b"a"]))

    def test_image_boundaries_cannot_be_confused(self):
        """Hashing a concatenation of image bytes would collide here — ['ab','c']
        and ['a','bc'] flatten to the same stream. Per-image hashes cannot."""
        self.assertNotEqual(
            request_key(model="m", prompt="p", crop_bytes=b"", image_bytes=[b"ab", b"c"]),
            request_key(model="m", prompt="p", crop_bytes=b"", image_bytes=[b"a", b"bc"]),
        )

    def test_empty_and_none_inputs_do_not_raise(self):
        self.assertTrue(request_key(model="", prompt="", crop_bytes=b"", image_bytes=[]))
        self.assertTrue(request_key(model=None, prompt=None, crop_bytes=None,
                                    image_bytes=[None]))

    def test_a_missing_image_is_distinct_from_no_images(self):
        self.assertNotEqual(
            request_key(model="m", prompt="p", crop_bytes=b"c", image_bytes=[None]),
            request_key(model="m", prompt="p", crop_bytes=b"c", image_bytes=[]),
        )

    def test_the_key_is_a_hex_digest(self):
        key = self.key()
        self.assertEqual(len(key), 64)
        int(key, 16)  # raises if not hex


# --------------------------------------------------------------------------- #
# Storage
# --------------------------------------------------------------------------- #

class TestReadWrite(_CacheTest):
    def test_a_miss_on_an_empty_cache_returns_none(self):
        self.assertIsNone(self.cache().get("k", ["u1"]))

    def test_a_stored_group_reads_back(self):
        c = self.cache()
        c.put("k", {"u1": 0.8, "u2": 0.4})
        self.assertEqual(c.get("k", ["u1", "u2"]), {"u1": 0.8, "u2": 0.4})

    def test_verdicts_survive_a_new_process(self):
        """The whole point: a quota spent today is still spent tomorrow."""
        self.cache().put("k", {"u1": 0.8})
        self.assertEqual(self.cache().get("k", ["u1"]), {"u1": 0.8})

    def test_a_partial_group_is_a_full_miss(self):
        """Half a batched verdict is not a verdict — the API call that would fill
        the gap has a different group composition, hence a different key."""
        c = self.cache()
        c.put("k", {"u1": 0.8})
        self.assertIsNone(c.get("k", ["u1", "u2"]))

    def test_a_different_key_does_not_match(self):
        c = self.cache()
        c.put("k1", {"u1": 0.8})
        self.assertIsNone(c.get("k2", ["u1"]))

    def test_an_empty_url_list_is_a_miss_not_an_empty_hit(self):
        """Returning {} would read as 'all verdicts present' and skip the call."""
        self.assertIsNone(self.cache().get("k", []))

    def test_one_record_is_written_per_product(self):
        self.cache().put("k", {"u1": 0.8, "u2": 0.4})
        self.assertEqual(len(self.lines()), 2)

    def test_put_returns_the_number_written(self):
        self.assertEqual(self.cache().put("k", {"u1": 0.1, "u2": 0.2}), 2)

    def test_putting_nothing_writes_nothing(self):
        c = self.cache()
        self.assertEqual(c.put("k", {}), 0)
        self.assertFalse(os.path.exists(self.path))

    def test_appends_do_not_truncate_earlier_verdicts(self):
        c = self.cache()
        c.put("k1", {"u1": 0.5})
        c2 = self.cache()
        c2.put("k2", {"u2": 0.6})
        fresh = self.cache()
        self.assertEqual(fresh.get("k1", ["u1"]), {"u1": 0.5})
        self.assertEqual(fresh.get("k2", ["u2"]), {"u2": 0.6})

    def test_a_later_record_wins(self):
        """Re-verifying an input should read back as the newest verdict, not the
        oldest, since the file is append-only."""
        self.cache().put("k", {"u1": 0.1})
        self.cache().put("k", {"u1": 0.9})
        self.assertEqual(self.cache().get("k", ["u1"]), {"u1": 0.9})

    def test_scores_round_trip_as_floats(self):
        self.cache().put("k", {"u1": 1})
        self.assertIsInstance(self.cache().get("k", ["u1"])["u1"], float)

    def test_parent_directories_are_created(self):
        nested = os.path.join(self.dir, "a", "b", "v.jsonl")
        VerdictCache(path=nested, enabled=True).put("k", {"u": 0.5})
        self.assertTrue(os.path.exists(nested))

    def test_unicode_urls_survive(self):
        url = "https://x.test/कुर्ता?q=नीला"
        self.cache().put("k", {url: 0.7})
        self.assertEqual(self.cache().get("k", [url]), {url: 0.7})


class TestAuditTrail(_CacheTest):
    def test_metadata_is_recorded_for_auditing(self):
        """The file doubles as the audit log: a suspicious score must be
        traceable to the input that produced it."""
        self.cache().put("k", {"u1": 0.8}, meta={
            "model": "gemini-2.5-flash", "crop": "abc123", "group_size": 3,
            "prompt_sha": "def456", "query": "blue Kurti",
        })
        rec = self.lines()[0]
        self.assertEqual(rec["model"], "gemini-2.5-flash")
        self.assertEqual(rec["crop"], "abc123")
        self.assertEqual(rec["group_size"], 3)
        self.assertEqual(rec["query"], "blue Kurti")

    def test_unexpected_metadata_keys_are_not_written(self):
        """Metadata is an allowlist, so a caller cannot smuggle a field that
        collides with the record's own schema."""
        self.cache().put("k", {"u1": 0.8}, meta={"score": 0.0, "key": "evil",
                                                 "v": 99, "junk": 1})
        rec = self.lines()[0]
        self.assertEqual(rec["score"], 0.8)
        self.assertEqual(rec["key"], "k")
        self.assertEqual(rec["v"], vc.RECORD_VERSION)
        self.assertNotIn("junk", rec)

    def test_every_record_is_timestamped(self):
        self.cache().put("k", {"u1": 0.8})
        self.assertRegex(self.lines()[0]["ts"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

    def test_records_carry_the_schema_version(self):
        self.cache().put("k", {"u1": 0.8})
        self.assertEqual(self.lines()[0]["v"], vc.RECORD_VERSION)

    def test_no_metadata_still_writes_a_valid_record(self):
        self.cache().put("k", {"u1": 0.8})
        self.assertEqual(self.lines()[0]["url"], "u1")


class TestCorruptionTolerance(_CacheTest):
    def _write(self, *raw):
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write("".join(line + "\n" for line in raw))

    def test_a_garbage_line_does_not_prevent_loading(self):
        """A bad cache line must never take a search down."""
        self._write("this is not json",
                    json.dumps({"v": 1, "key": "k", "url": "u", "score": 0.5}))
        with self.assertLogs("app.tools.vision.verdict_cache", level="WARNING"):
            self.assertEqual(self.cache().get("k", ["u"]), {"u": 0.5})

    def test_a_future_schema_version_is_skipped(self):
        self._write(json.dumps({"v": 99, "key": "k", "url": "u", "score": 0.5}))
        with self.assertLogs("app.tools.vision.verdict_cache", level="WARNING"):
            self.assertIsNone(self.cache().get("k", ["u"]))

    def test_a_record_missing_fields_is_skipped(self):
        self._write(json.dumps({"v": 1, "key": "k"}))
        with self.assertLogs("app.tools.vision.verdict_cache", level="WARNING"):
            self.assertIsNone(self.cache().get("k", ["u"]))

    def test_a_non_numeric_score_is_skipped(self):
        self._write(json.dumps({"v": 1, "key": "k", "url": "u", "score": "high"}))
        with self.assertLogs("app.tools.vision.verdict_cache", level="WARNING"):
            self.assertIsNone(self.cache().get("k", ["u"]))

    def test_blank_lines_are_ignored_without_warning(self):
        self._write("", "   ",
                    json.dumps({"v": 1, "key": "k", "url": "u", "score": 0.5}))
        c = self.cache()
        self.assertEqual(c.get("k", ["u"]), {"u": 0.5})

    def test_skipped_lines_are_counted_in_the_warning(self):
        self._write("bad", "worse",
                    json.dumps({"v": 1, "key": "k", "url": "u", "score": 0.5}))
        with self.assertLogs("app.tools.vision.verdict_cache", level="WARNING") as cm:
            self.cache().get("k", ["u"])
        self.assertIn("2", "\n".join(cm.output))

    def test_a_missing_file_is_not_an_error(self):
        c = VerdictCache(path=os.path.join(self.dir, "absent.jsonl"), enabled=True)
        self.assertIsNone(c.get("k", ["u"]))
        self.assertEqual(c.stats()["entries"], 0)

    def test_an_unwritable_path_degrades_instead_of_raising(self):
        """Losing a cache entry is a cost; losing the search that produced it is
        a bug."""
        c = VerdictCache(path="/proc/nonexistent-dir/v.jsonl", enabled=True)
        with self.assertLogs("app.tools.vision.verdict_cache", level="WARNING"):
            self.assertEqual(c.put("k", {"u": 0.5}), 0)

    def test_a_failed_write_is_not_reported_as_cached(self):
        """If the write failed, the verdict must be recomputed next time rather
        than read back from memory and believed to be durable."""
        c = VerdictCache(path="/proc/nonexistent-dir/v.jsonl", enabled=True)
        with self.assertLogs("app.tools.vision.verdict_cache", level="WARNING"):
            c.put("k", {"u": 0.5})
        self.assertIsNone(c.get("k", ["u"]))

    def test_an_unreadable_file_degrades_instead_of_raising(self):
        with mock.patch("builtins.open", side_effect=OSError("EIO")):
            with self.assertLogs("app.tools.vision.verdict_cache", level="WARNING"):
                self.assertIsNone(self.cache().get("k", ["u"]))


class TestEnabledFlag(_CacheTest):
    def test_a_disabled_cache_never_reads(self):
        self.cache().put("k", {"u": 0.5})
        self.assertIsNone(self.cache(enabled=False).get("k", ["u"]))

    def test_a_disabled_cache_never_writes(self):
        self.assertEqual(self.cache(enabled=False).put("k", {"u": 0.5}), 0)
        self.assertFalse(os.path.exists(self.path))

    def test_the_env_flag_disables_the_cache(self):
        for value in ("0", "false", "FALSE", "off", "no"):
            os.environ["FSA_VERDICT_CACHE"] = value
            self.assertFalse(vc.cache_enabled(), value)

    def test_the_cache_is_on_by_default(self):
        os.environ.pop("FSA_VERDICT_CACHE", None)
        self.assertTrue(vc.cache_enabled())

    def test_an_unrecognised_flag_value_leaves_it_enabled(self):
        """Fail toward working: a typo'd flag must not silently start burning
        quota on every re-run."""
        os.environ["FSA_VERDICT_CACHE"] = "maybe"
        self.assertTrue(vc.cache_enabled())

    def test_an_empty_flag_leaves_it_enabled(self):
        os.environ["FSA_VERDICT_CACHE"] = ""
        self.assertTrue(vc.cache_enabled())

    def test_the_explicit_argument_overrides_the_env(self):
        os.environ["FSA_VERDICT_CACHE"] = "0"
        self.assertTrue(VerdictCache(path=self.path, enabled=True).enabled)


class TestStats(_CacheTest):
    def test_hits_count_verdicts_served(self):
        c = self.cache()
        c.put("k", {"u1": 0.1, "u2": 0.2})
        c.get("k", ["u1", "u2"])
        self.assertEqual(c.stats()["hits"], 2)

    def test_a_partial_miss_counts_the_whole_group_as_missed(self):
        """The group is what gets recomputed, so the group is what the cost
        metric must reflect."""
        c = self.cache()
        c.put("k", {"u1": 0.1})
        c.get("k", ["u1", "u2", "u3"])
        self.assertEqual(c.stats()["misses"], 3)
        self.assertEqual(c.stats()["hits"], 0)

    def test_writes_are_counted(self):
        c = self.cache()
        c.put("k", {"u1": 0.1, "u2": 0.2})
        self.assertEqual(c.stats()["writes"], 2)

    def test_entries_counts_distinct_key_url_pairs(self):
        c = self.cache()
        c.put("k", {"u1": 0.1})
        c.put("k", {"u1": 0.9})
        self.assertEqual(c.stats()["entries"], 1)

    def test_stats_reports_the_enabled_flag_and_path(self):
        s = self.cache().stats()
        self.assertTrue(s["enabled"])
        self.assertEqual(s["path"], self.path)


class TestSingleton(_CacheTest):
    def test_get_verdict_cache_is_stable_within_a_process(self):
        self.assertIs(vc.get_verdict_cache(), vc.get_verdict_cache())

    def test_reset_picks_up_a_changed_path(self):
        first = vc.get_verdict_cache()
        other = os.path.join(self.dir, "other.jsonl")
        os.environ["FSA_VERDICT_CACHE_PATH"] = other
        vc.reset_verdict_cache()
        self.assertIsNot(vc.get_verdict_cache(), first)
        self.assertEqual(vc.get_verdict_cache().path, other)

    def test_the_default_path_honours_the_env_override(self):
        os.environ["FSA_VERDICT_CACHE_PATH"] = "/tmp/somewhere.jsonl"
        self.assertEqual(vc.default_cache_path(), "/tmp/somewhere.jsonl")

    def test_the_default_path_lands_in_the_data_dir(self):
        os.environ.pop("FSA_VERDICT_CACHE_PATH", None)
        from app.core.paths import DATA_DIR
        self.assertTrue(vc.default_cache_path().startswith(DATA_DIR))


# --------------------------------------------------------------------------- #
# The worker's use of it — where the saved API call is observable
# --------------------------------------------------------------------------- #

class _StubClient:
    """Counts requests and returns a descending score per product image."""

    def __init__(self, fail=False):
        self.requests = []
        self.fail = fail
        self.chat = self
        self.completions = self

    async def create(self, **kw):
        self.requests.append(kw)
        if self.fail:
            raise RuntimeError("429 quota exceeded")
        content = kw["messages"][0]["content"]
        n = sum(1 for c in content if c["type"] == "image_url") - 1  # minus the crop
        body = json.dumps({"scores": [round(0.9 - 0.1 * i, 2) for i in range(n)]})
        return mock.Mock(choices=[mock.Mock(message=mock.Mock(content=body))])

    def product_images(self, index=0):
        content = self.requests[index]["messages"][0]["content"]
        return sum(1 for c in content if c["type"] == "image_url") - 1


class TestWorkerVerification(_CacheTest):
    """Drives worker.vlm_verify directly. No network, no model weights."""

    def setUp(self):
        super().setUp()
        from app.planner import worker as worker_module
        self.W = worker_module
        self.client = _StubClient()
        patches = [
            mock.patch.object(self.W, "get_openai_client", lambda: self.client),
            mock.patch.object(self.W, "get_vlm_model", lambda: "stub-model"),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def worker(self, crop=b"CROP"):
        item = ClothingItem(id=1, category="Kurti", color="blue", confidence=0.9)
        return self.W.RetrievalWorker(item_id=1, query_item=item, crop_bytes=crop)

    def candidates(self, n, image_prefix="IMG", url_prefix="p"):
        return [
            (Product(title=f"Kurti {i}", brand="Brand", price=999.0,
                     url=f"https://x.test/{url_prefix}{i}",
                     image_url=f"https://x.test/i{i}.jpg", marketplace="Myntra"),
             0.7, f"{image_prefix}{i}".encode(), True)
            for i in range(n)
        ]

    def verify(self, worker, cands):
        return asyncio.run(worker.vlm_verify(cands))

    # -- the saved call ------------------------------------------------------ #

    def test_a_cold_verification_calls_the_provider(self):
        w = self.worker()
        scores = self.verify(w, self.candidates(3))
        self.assertEqual(len(self.client.requests), 1)
        self.assertEqual(len(scores), 3)
        self.assertEqual(w.verify_api_calls, 1)
        self.assertEqual(w.verify_cache_misses, 3)

    def test_repeating_the_same_verification_makes_no_request(self):
        self.verify(self.worker(), self.candidates(3))
        w2 = self.worker()
        self.verify(w2, self.candidates(3))
        self.assertEqual(len(self.client.requests), 1)
        self.assertEqual(w2.verify_api_calls, 0)
        self.assertEqual(w2.verify_cache_hits, 3)

    def test_the_cached_scores_are_identical_to_the_live_ones(self):
        """Reproducibility is the point: an unrelated change must not move the
        relevance numbers."""
        live = self.verify(self.worker(), self.candidates(3))
        cached = self.verify(self.worker(), self.candidates(3))
        self.assertEqual(live, cached)

    def test_a_changed_product_image_forces_a_fresh_call(self):
        self.verify(self.worker(), self.candidates(3))
        changed = self.candidates(3)
        changed[2] = (changed[2][0], 0.7, b"DIFFERENT", True)
        self.verify(self.worker(), changed)
        self.assertEqual(len(self.client.requests), 2)

    def test_a_changed_crop_forces_a_fresh_call(self):
        self.verify(self.worker(), self.candidates(3))
        self.verify(self.worker(crop=b"OTHERCROP"), self.candidates(3))
        self.assertEqual(len(self.client.requests), 2)

    def test_a_changed_model_forces_a_fresh_call(self):
        self.verify(self.worker(), self.candidates(3))
        with mock.patch.object(self.W, "get_vlm_model", lambda: "other-model"):
            self.verify(self.worker(), self.candidates(3))
        self.assertEqual(len(self.client.requests), 2)

    def test_a_changed_query_attribute_forces_a_fresh_call(self):
        """The declared category/colour is in the prompt, so it changes the
        question being asked even for identical images."""
        self.verify(self.worker(), self.candidates(3))
        item = ClothingItem(id=1, category="Kurti", color="red", confidence=0.9)
        w = self.W.RetrievalWorker(item_id=1, query_item=item, crop_bytes=b"CROP")
        self.verify(w, self.candidates(3))
        self.assertEqual(len(self.client.requests), 2)

    def test_a_smaller_group_of_the_same_products_forces_a_fresh_call(self):
        """Batched scoring is relative, so two products judged alone are not the
        same measurement as the same two inside a group of three."""
        self.verify(self.worker(), self.candidates(3))
        self.verify(self.worker(), self.candidates(3)[:2])
        self.assertEqual(len(self.client.requests), 2)

    def test_disabling_the_cache_makes_every_round_call_out(self):
        os.environ["FSA_VERDICT_CACHE"] = "0"
        vc.reset_verdict_cache()
        self.verify(self.worker(), self.candidates(3))
        self.verify(self.worker(), self.candidates(3))
        self.assertEqual(len(self.client.requests), 2)

    # -- chunking ----------------------------------------------------------- #

    def test_chunk_one_sends_one_request_per_product(self):
        os.environ["FSA_VLM_VERIFY_CHUNK"] = "1"
        w = self.worker()
        scores = self.verify(w, self.candidates(4))
        self.assertEqual(len(self.client.requests), 4)
        self.assertEqual(len(scores), 4)
        self.assertEqual(w.verify_api_calls, 4)

    def test_chunk_one_makes_individual_verdicts_reusable(self):
        """This is the mode that makes a verify-top-K sweep affordable: an
        overlapping group only pays for the products it has not seen."""
        os.environ["FSA_VLM_VERIFY_CHUNK"] = "1"
        self.verify(self.worker(), self.candidates(4))
        self.assertEqual(len(self.client.requests), 4)

        w = self.worker()
        overlapping = self.candidates(6)[2:]      # 2 seen, 2 new
        self.verify(w, overlapping)
        self.assertEqual(len(self.client.requests), 6)
        self.assertEqual(w.verify_cache_hits, 2)
        self.assertEqual(w.verify_api_calls, 2)

    def test_chunk_two_groups_products_in_pairs(self):
        os.environ["FSA_VLM_VERIFY_CHUNK"] = "2"
        self.verify(self.worker(), self.candidates(5))
        self.assertEqual(len(self.client.requests), 3)   # 2 + 2 + 1
        self.assertEqual(self.client.product_images(0), 2)
        self.assertEqual(self.client.product_images(2), 1)

    def test_chunk_zero_is_a_single_batched_request(self):
        os.environ["FSA_VLM_VERIFY_CHUNK"] = "0"
        self.verify(self.worker(), self.candidates(6))
        self.assertEqual(len(self.client.requests), 1)
        self.assertEqual(self.client.product_images(0), 6)

    def test_a_non_numeric_chunk_setting_falls_back_to_one_batch(self):
        os.environ["FSA_VLM_VERIFY_CHUNK"] = "banana"
        with self.assertLogs("app", level="WARNING"):
            self.assertEqual(self.W.verify_chunk_size(), 0)

    def test_a_negative_chunk_setting_falls_back_to_one_batch(self):
        os.environ["FSA_VLM_VERIFY_CHUNK"] = "-3"
        self.assertEqual(self.W.verify_chunk_size(), 0)

    def test_the_chunk_setting_is_read_per_call_not_at_import(self):
        os.environ["FSA_VLM_VERIFY_CHUNK"] = "1"
        self.assertEqual(self.W.verify_chunk_size(), 1)
        os.environ["FSA_VLM_VERIFY_CHUNK"] = "4"
        self.assertEqual(self.W.verify_chunk_size(), 4)

    # -- failure and degradation ------------------------------------------- #

    def test_a_provider_failure_returns_no_verdicts(self):
        self.client.fail = True
        w = self.worker()
        with self.assertLogs("app", level="WARNING"):
            self.assertEqual(self.verify(w, self.candidates(3)), {})

    def test_a_failed_call_still_counts_against_quota(self):
        """A 429 was a request. A cost metric that only counts successes
        understates cost exactly when things are going wrong."""
        self.client.fail = True
        w = self.worker()
        with self.assertLogs("app", level="WARNING"):
            self.verify(w, self.candidates(3))
        self.assertEqual(w.verify_api_calls, 1)

    def test_a_failure_writes_nothing_to_the_cache(self):
        self.client.fail = True
        with self.assertLogs("app", level="WARNING"):
            self.verify(self.worker(), self.candidates(3))
        self.assertFalse(os.path.exists(self.path))

    def test_a_failure_never_reaches_the_cache_writer(self):
        """Two independent guards keep a failed call out of the cache: the caller
        checks it got scores, and put() refuses empty input. This pins the
        caller's guard specifically — otherwise deleting it looks harmless,
        because put() would quietly absorb the mistake until the day it changed."""
        self.client.fail = True
        cache = vc.get_verdict_cache()
        with mock.patch.object(cache, "put", wraps=cache.put) as spy:
            with self.assertLogs("app", level="WARNING"):
                self.verify(self.worker(), self.candidates(3))
        spy.assert_not_called()

    def test_a_quota_failure_stops_the_next_round_from_trying(self):
        """The circuit breaker's whole purpose. Before it, every subsequent round
        of a quota-exhausted search paid seconds to be refused again — measured at
        15.3s, 24.7% of one real search's wall-clock."""
        self.client.fail = True
        with self.assertLogs("app", level="WARNING"):
            self.verify(self.worker(), self.candidates(3))
        self.assertEqual(len(self.client.requests), 1)

        self.client.fail = False
        scores = self.verify(self.worker(), self.candidates(3, image_prefix="B",
                                                            url_prefix="b"))
        self.assertEqual(len(self.client.requests), 1, "breaker should be open")
        self.assertEqual(scores, {})

    def test_skipped_candidates_are_counted_separately_from_cache_hits(self):
        """A quota-limited search must not look like a well-cached one."""
        self.client.fail = True
        with self.assertLogs("app", level="WARNING"):
            self.verify(self.worker(), self.candidates(3))
        w = self.worker()
        self.verify(w, self.candidates(2, image_prefix="B", url_prefix="b"))
        self.assertEqual(w.verify_skipped_breaker, 2)
        self.assertEqual(w.verify_cache_hits, 0)
        self.assertEqual(w.verify_api_calls, 0)

    def test_a_transient_failure_does_not_stop_the_next_round(self):
        """A timeout is not a budget problem. Tripping on one would trade a
        network blip for a quiet, wholesale quality regression."""
        async def timeout(**kw):
            self.client.requests.append(kw)
            raise TimeoutError("read timed out")

        with mock.patch.object(self.client, "create", timeout):
            with self.assertLogs("app", level="WARNING"):
                self.verify(self.worker(), self.candidates(3))
        scores = self.verify(self.worker(), self.candidates(3))
        self.assertEqual(len(self.client.requests), 2)
        self.assertEqual(len(scores), 3)

    def test_cached_verdicts_are_still_served_while_the_breaker_is_open(self):
        """Opening the breaker must not throw away verdicts already paid for —
        the cache read happens before the skip decision."""
        first = self.verify(self.worker(), self.candidates(3))
        self.client.fail = True
        with self.assertLogs("app", level="WARNING"):
            self.verify(self.worker(), self.candidates(3, image_prefix="B",
                                                       url_prefix="b"))
        w = self.worker()
        self.assertEqual(self.verify(w, self.candidates(3)), first)
        self.assertEqual(w.verify_cache_hits, 3)

    def test_verification_resumes_once_the_cooldown_expires(self):
        """Without this the breaker is an off switch, not a circuit breaker."""
        from app.core.vlm_breaker import VLMBreaker, install_vlm_breaker

        clock = _FakeClock()
        install_vlm_breaker(VLMBreaker(clock=clock))
        self.client.fail = True
        with self.assertLogs("app", level="WARNING"):
            self.verify(self.worker(), self.candidates(3))

        self.client.fail = False
        clock.advance(10.0)             # still cooling down
        self.verify(self.worker(), self.candidates(3, image_prefix="B", url_prefix="b"))
        self.assertEqual(len(self.client.requests), 1)

        clock.advance(3600.0)           # past any cooldown
        scores = self.verify(self.worker(),
                             self.candidates(3, image_prefix="C", url_prefix="c"))
        self.assertEqual(len(self.client.requests), 2)
        self.assertEqual(len(scores), 3)

    def test_no_client_means_no_verification(self):
        with mock.patch.object(self.W, "get_openai_client", lambda: None):
            self.assertEqual(self.verify(self.worker(), self.candidates(3)), {})

    def test_a_text_only_search_skips_verification(self):
        """Nothing to compare against, so there is no verdict to make or cache."""
        self.assertEqual(self.verify(self.worker(crop=None), self.candidates(3)), {})
        self.assertEqual(len(self.client.requests), 0)

    def test_candidates_without_images_are_skipped(self):
        cands = [(p, s, None, e) for p, s, _, e in self.candidates(3)]
        self.assertEqual(self.verify(self.worker(), cands), {})
        self.assertEqual(len(self.client.requests), 0)

    def test_only_the_candidates_with_images_are_sent(self):
        cands = self.candidates(3)
        cands[1] = (cands[1][0], 0.7, None, True)
        scores = self.verify(self.worker(), cands)
        self.assertEqual(self.client.product_images(0), 2)
        self.assertNotIn(cands[1][0].url, scores)

    def test_duplicate_urls_are_sent_once(self):
        """Two entries with one URL would collide on the cache record's url
        field, and the second would silently overwrite the first."""
        cands = self.candidates(2)
        scores = self.verify(self.worker(), cands + [cands[0]])
        self.assertEqual(self.client.product_images(0), 2)
        self.assertEqual(len(scores), 2)

    def test_a_short_score_list_leaves_the_extra_products_unverified(self):
        """A truncated response must not shift scores onto the wrong products."""
        async def short(**kw):
            self.client.requests.append(kw)
            return mock.Mock(choices=[mock.Mock(message=mock.Mock(
                content=json.dumps({"scores": [0.9]})))])

        cands = self.candidates(3)
        with mock.patch.object(self.client, "create", short):
            scores = self.verify(self.worker(), cands)
        self.assertEqual(list(scores), [cands[0][0].url])

    def test_scores_are_clamped_into_range(self):
        async def wild(**kw):
            self.client.requests.append(kw)
            return mock.Mock(choices=[mock.Mock(message=mock.Mock(
                content=json.dumps({"scores": [5.0, -2.0]})))])

        with mock.patch.object(self.client, "create", wild):
            scores = self.verify(self.worker(), self.candidates(2))
        self.assertEqual(sorted(scores.values()), [0.0, 1.0])

    # -- accounting --------------------------------------------------------- #

    def test_the_verify_span_and_the_call_counter_agree(self):
        """Two numbers that both claim to count API calls must never disagree."""
        w = self.worker()
        self.verify(w, self.candidates(3))
        self.assertEqual(w.spans.snapshot()["stages"]["verify"]["calls"],
                         w.verify_api_calls)

    def test_they_still_agree_when_the_call_fails(self):
        self.client.fail = True
        w = self.worker()
        with self.assertLogs("app", level="WARNING"):
            self.verify(w, self.candidates(3))
        self.assertEqual(w.spans.snapshot()["stages"]["verify"]["calls"],
                         w.verify_api_calls)

    def test_a_cache_hit_records_no_verify_time(self):
        """Verify time must mean provider time, so the cache's latency benefit is
        visible in the stage breakdown rather than hidden inside it."""
        self.verify(self.worker(), self.candidates(3))
        w = self.worker()
        self.verify(w, self.candidates(3))
        self.assertNotIn("verify", w.spans.snapshot()["stages"])

    def test_the_verify_span_counts_the_products_sent(self):
        w = self.worker()
        self.verify(w, self.candidates(4))
        self.assertEqual(w.spans.snapshot()["stages"]["verify"]["items"], 4)

    def test_counters_accumulate_across_rounds(self):
        w = self.worker()
        self.verify(w, self.candidates(2))
        self.verify(w, self.candidates(3, image_prefix="OTHER", url_prefix="q"))
        self.assertEqual(w.verify_api_calls, 2)
        self.assertEqual(w.verify_cache_misses, 5)

    def test_a_worker_starts_with_zeroed_counters(self):
        w = self.worker()
        self.assertEqual((w.verify_api_calls, w.verify_cache_hits,
                          w.verify_cache_misses), (0, 0, 0))

    def test_a_worker_gets_its_own_recorder_when_none_is_passed(self):
        self.assertIsNot(self.worker().spans, self.worker().spans)

    def test_a_shared_recorder_is_used_when_passed(self):
        from app.core.timing import SpanRecorder
        shared = SpanRecorder()
        item = ClothingItem(id=1, category="Kurti", color="blue", confidence=0.9)
        w = self.W.RetrievalWorker(item_id=1, query_item=item,
                                   crop_bytes=b"CROP", spans=shared)
        self.assertIs(w.spans, shared)


class TestVerifyPrompt(_CacheTest):
    def setUp(self):
        super().setUp()
        from app.planner import worker as worker_module
        self.W = worker_module

    def worker(self):
        item = ClothingItem(id=1, category="Kurti", color="navy blue", confidence=0.9)
        return self.W.RetrievalWorker(item_id=1, query_item=item, crop_bytes=b"CROP")

    def group(self, n):
        return [(Product(title=f"Kurti {i}", brand="B", price=1.0,
                         url=f"u{i}", image_url=f"i{i}", marketplace="M"),
                 f"IMG{i}".encode()) for i in range(n)]

    def test_the_prompt_states_the_product_count(self):
        prompt = self.worker()._verify_prompt(self.group(3))
        self.assertIn("next 3 images", prompt)
        self.assertIn("exactly 3 numbers", prompt)

    def test_a_single_product_reads_grammatically(self):
        prompt = self.worker()._verify_prompt(self.group(1))
        self.assertIn("next 1 image is", prompt)

    def test_the_prompt_carries_the_query_attributes(self):
        prompt = self.worker()._verify_prompt(self.group(1))
        self.assertIn("Kurti", prompt)
        self.assertIn("navy blue", prompt)

    def test_products_are_listed_in_order(self):
        prompt = self.worker()._verify_prompt(self.group(3))
        self.assertLess(prompt.index("Product 1"), prompt.index("Product 2"))
        self.assertLess(prompt.index("Product 2"), prompt.index("Product 3"))

    def test_the_json_shape_survives_formatting(self):
        """The template's literal braces must not be eaten by str.format."""
        prompt = self.worker()._verify_prompt(self.group(2))
        self.assertIn('{"scores": [s1, s2, ...]}', prompt)

    def test_the_prompt_is_a_pure_function_of_the_group(self):
        w = self.worker()
        self.assertEqual(w._verify_prompt(self.group(2)),
                         w._verify_prompt(self.group(2)))

    def test_long_titles_are_truncated(self):
        long_title = "X" * 400
        group = [(Product(title=long_title, brand="B", price=1.0, url="u",
                          image_url="i", marketplace="M"), b"IMG")]
        self.assertNotIn("X" * 200, self.worker()._verify_prompt(group))


if __name__ == "__main__":
    unittest.main()
