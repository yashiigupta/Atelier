"""
Tests for listing completeness: image/price enrichment, and never presenting a
listing we could not read as a top pick.

Both problems had the same visible symptom — results rendering as a blank grey
tile with "—" instead of a price — and two different causes:

1. `enrich_og_images` used regexes requiring DOUBLE-quoted attributes, so
   `<meta property='og:image' ...>` (single quotes, as Savana emits) never
   matched. Image enrichment silently failed for every DuckDuckGo-routed
   marketplace, which also meant those listings could never win a search: an
   imageless candidate's visual score is capped below what a real embedding
   comparison produces.
2. Nothing stopped an unreadable listing from being labelled "Best match".
"""

import unittest

from app.planner.worker import RetrievalWorker, PRESENTABLE_FARS_TOLERANCE
from app.schemas.fashion import FARSSubScores, Product, ProductMatch
from app.tools.search.marketplace_tool import DuckDuckGoScraper


def _match(url, fars, image_url="https://img/x.jpg", price=499.0, visual=None):
    v = fars if visual is None else visual
    return ProductMatch(
        product=Product(title="t", brand="b", price=price, url=url,
                        image_url=image_url, marketplace="Savana"),
        fars_score=fars,
        sub_scores=FARSSubScores(visual=v, color=1.0, fabric=0.5, pattern=0.5,
                                 fit=0.5, price=1.0, availability=1.0, total=fars),
        explanation="",
    )


class TestMetadataExtraction(unittest.TestCase):
    """Pure parsing — no network."""

    def test_single_quoted_og_image_is_found(self):
        # THE regression. Savana emits exactly this form.
        html = "<html><head><meta property='og:image' content='https://img105/x_w540.jpg' /></head></html>"
        self.assertEqual(DuckDuckGoScraper._extract_image(html),
                         "https://img105/x_w540.jpg")

    def test_double_quoted_og_image_still_works(self):
        html = '<meta property="og:image" content="https://img/y.jpg">'
        self.assertEqual(DuckDuckGoScraper._extract_image(html), "https://img/y.jpg")

    def test_attribute_order_does_not_matter(self):
        # The old regexes needed property-before-content or content-before-property
        # as two separate patterns; a parser doesn't care.
        html = '<meta content="https://img/z.jpg" property="og:image">'
        self.assertEqual(DuckDuckGoScraper._extract_image(html), "https://img/z.jpg")

    def test_twitter_card_is_a_fallback(self):
        html = '<meta name="twitter:image" content="https://img/tw.jpg">'
        self.assertEqual(DuckDuckGoScraper._extract_image(html), "https://img/tw.jpg")

    def test_sprites_and_icons_are_not_mistaken_for_products(self):
        html = ('<img src="https://cdn/sprite-set.png">'
                '<img src="https://cdn/site-logo.svg">'
                '<img src="https://cdn/goods-pic/real-product.jpg">')
        self.assertEqual(DuckDuckGoScraper._extract_image(html),
                         "https://cdn/goods-pic/real-product.jpg")

    def test_no_image_returns_none_rather_than_a_guess(self):
        self.assertIsNone(DuckDuckGoScraper._extract_image("<html><body>no images</body></html>"))

    def test_discounted_price_wins_over_list_price(self):
        # Savana's naming is counter-intuitive: salesPrice is the MRP and
        # promotePrice is what the shopper actually pays. Showing the MRP would
        # overstate the cost of every discounted item.
        html = '{"salesPrice":"990","promotePrice":"495","discountValue":50}'
        self.assertEqual(DuckDuckGoScraper._extract_price(html), 495.0)

    def test_list_price_used_when_there_is_no_discount(self):
        self.assertEqual(DuckDuckGoScraper._extract_price('{"salesPrice":990}'), 990.0)

    def test_rendered_rupee_amount_as_last_resort(self):
        self.assertEqual(DuckDuckGoScraper._extract_price('<span>₹1,299</span>'), 1299.0)

    def test_no_price_returns_zero_not_a_fabricated_number(self):
        self.assertEqual(DuckDuckGoScraper._extract_price("<html>no prices here</html>"), 0.0)


class TestPresentability(unittest.TestCase):
    def test_requires_both_image_and_price(self):
        self.assertTrue(RetrievalWorker.is_presentable(_match("u1", 0.8)))
        self.assertFalse(RetrievalWorker.is_presentable(_match("u2", 0.8, image_url="")))
        self.assertFalse(RetrievalWorker.is_presentable(_match("u3", 0.8, price=0)))
        self.assertFalse(RetrievalWorker.is_presentable(
            _match("u4", 0.8, image_url="", price=0)))


class TestTopPickPrefersReadableListings(unittest.TestCase):
    def _worker(self):
        from app.schemas.fashion import ClothingItem
        return RetrievalWorker(
            item_id=1,
            query_item=ClothingItem(id=1, category="Top", color="Brown", confidence=1.0),
            crop_bytes=None,
        )

    def test_unreadable_top_pick_is_swapped_for_a_close_readable_one(self):
        # This is the reported symptom: a 77% "BEST MATCH" rendering as a white
        # box with no price, while a perfectly good 73% listing sat below it.
        w = self._worker()
        blank = _match("blank", 0.77, image_url="", price=0)
        good = _match("good", 0.73)
        chosen = w._prefer_presentable([blank, good], blank)
        self.assertEqual(chosen.product.url, "good")

    def test_a_readable_top_pick_is_left_alone(self):
        w = self._worker()
        good = _match("good", 0.80)
        worse = _match("worse", 0.60)
        self.assertIs(w._prefer_presentable([good, worse], good), good)

    def test_we_do_not_sacrifice_too_much_ranking_quality(self):
        # A far-worse readable listing should NOT displace a strong match; past
        # the tolerance we keep the best result and let the UI flag it.
        w = self._worker()
        blank = _match("blank", 0.90, image_url="", price=0)
        far_worse = _match("far_worse", 0.90 - PRESENTABLE_FARS_TOLERANCE - 0.05)
        self.assertEqual(
            w._prefer_presentable([blank, far_worse], blank).product.url, "blank")

    def test_nothing_readable_at_all_still_returns_a_result(self):
        # A sparse search must degrade to "here is what we found, flagged" rather
        # than to an empty result set.
        w = self._worker()
        blank = _match("blank", 0.70, image_url="", price=0)
        self.assertEqual(w._prefer_presentable([blank], blank).product.url, "blank")

    def test_alternative_slots_prefer_readable_listings(self):
        w = self._worker()
        w.results_per_item = 3
        best = _match("best", 0.85)
        blank_hi = _match("blank_hi", 0.84, image_url="", price=0)
        good_lo = _match("good_lo", 0.70, price=250.0)
        good_lo2 = _match("good_lo2", 0.68, price=800.0)
        picks = w._select_diverse([best, blank_hi, good_lo, good_lo2], best)
        urls = [p.product.url for p in picks]
        self.assertEqual(len(picks), 3)
        self.assertNotIn("blank_hi", urls,
                         "a higher-scoring but unreadable listing should not take "
                         "a slot while readable ones remain")

    def test_unreadable_listings_still_fill_slots_when_nothing_else_is_left(self):
        w = self._worker()
        w.results_per_item = 3
        best = _match("best", 0.85)
        blank1 = _match("blank1", 0.80, image_url="", price=0)
        blank2 = _match("blank2", 0.75, image_url="", price=0)
        picks = w._select_diverse([best, blank1, blank2], best)
        self.assertEqual(len(picks), 3, "should still return the requested count")

    def test_budget_pick_never_has_an_unknown_price(self):
        # Offering a "Budget pick" whose price we don't know is meaningless.
        w = self._worker()
        w.results_per_item = 3
        best = _match("best", 0.85, price=1200.0)
        nopriced = _match("nopriced", 0.83, price=0)
        cheap = _match("cheap", 0.70, price=300.0)
        picks = w._select_diverse([best, nopriced, cheap], best)
        budget = [p for p in picks if p.label == "Budget pick"]
        for b in budget:
            self.assertGreater(b.product.price, 0)


if __name__ == "__main__":
    unittest.main()
