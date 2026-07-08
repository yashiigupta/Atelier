import unittest
from app.schemas.fashion import ClothingItem, Product
from app.tools.ranking.fars import calculate_fars_score

class TestFARS(unittest.TestCase):
    def setUp(self):
        # Create a mock query item (Lavender cotton chikankari calf-length straight kurti)
        self.query_item = ClothingItem(
            id=1,
            category="Kurti",
            color="Lavender",
            fabric="Cotton",
            pattern="Chikankari",
            fit="Straight",
            sleeve="Three Quarter",
            neckline="Round",
            length="Calf",
            confidence=0.95
        )

    def test_exact_match(self):
        # Exact match product
        product = Product(
            title="Women Lavender Chikankari Cotton Straight Kurti",
            brand="Anouk",
            price=599.0,
            url="https://example.com/p1",
            image_url="https://example.com/img1",
            marketplace="Myntra"
        )
        
        # Test with visual similarity 0.90
        sub_scores = calculate_fars_score(
            query_item=self.query_item,
            product=product,
            visual_sim_score=0.90,
            target_price=600.0
        )
        
        self.assertEqual(sub_scores.color, 1.0)
        self.assertEqual(sub_scores.fabric, 1.0)
        self.assertEqual(sub_scores.pattern, 1.0)
        self.assertEqual(sub_scores.total, 0.89)

    def test_synonym_color_match(self):
        # Product with purple color instead of lavender
        product = Product(
            title="Women Purple Solid Cotton Kurti",
            brand="Biba",
            price=799.0,
            url="https://example.com/p2",
            image_url="https://example.com/img2",
            marketplace="Ajio"
        )
        
        sub_scores = calculate_fars_score(
            query_item=self.query_item,
            product=product,
            visual_sim_score=0.80
        )
        
        # Color match should be 0.7 due to Lavender -> Purple synonym
        self.assertEqual(sub_scores.color, 0.7)
        self.assertEqual(sub_scores.fabric, 1.0)

    def test_mismatched_fabric(self):
        # Product with silk instead of cotton
        product = Product(
            title="Women Lavender Silk Chikankari Kurti",
            brand="Sangria",
            price=1200.0,
            url="https://example.com/p3",
            image_url="https://example.com/img3",
            marketplace="Myntra"
        )
        
        sub_scores = calculate_fars_score(
            query_item=self.query_item,
            product=product,
            visual_sim_score=0.80
        )
        
        # Fabric is silk (mismatch for cotton) -> fabric score should be 0.0
        self.assertEqual(sub_scores.fabric, 0.0)

    def test_true_match_clears_threshold(self):
        # A genuine set match whose title (as sellers write them) does NOT
        # spell out fabric/pattern. Old behaviour dragged this to the low 0.6s
        # via 0.5 defaults; with renormalization + visual verification it must
        # be able to clear a 0.90 confidence threshold.
        query = ClothingItem(
            id=9, category="Kurta Set", color="Rust Orange",
            fabric="Cotton", pattern="Printed", fit="Anarkali", confidence=1.0
        )
        product = Product(
            title="Women Rust Orange Anarkali Kurta Pant Dupatta Set",
            brand="Klosia", price=1299.0,
            url="https://www.amazon.in/dp/EXACT",
            image_url="https://m.media-amazon.com/images/I/exact.jpg",
            marketplace="Amazon"
        )
        sub = calculate_fars_score(
            query_item=query, product=product,
            visual_sim_score=0.92, visual_verified=True
        )
        self.assertGreaterEqual(sub.total, 0.90)

    def test_unassessable_attrs_do_not_penalize(self):
        # Same strong visual/color match; product silent on fabric AND pattern,
        # no verification. Those components must be EXCLUDED (not scored 0.5),
        # so the total stays high rather than being dragged into the 0.6s.
        query = ClothingItem(
            id=10, category="Kurti", color="Blue",
            fabric="Cotton", pattern="Floral", confidence=1.0
        )
        product = Product(
            title="Women Blue Kurti", brand="Generic", price=500.0,
            url="https://example.com/x", image_url="https://example.com/x.jpg",
            marketplace="Myntra"
        )
        sub = calculate_fars_score(query_item=query, product=product, visual_sim_score=0.80)
        # visual .35*.8 + color .20*1 + avail .05*1 over weight_sum .60
        expected = (0.35 * 0.80 + 0.20 * 1.0 + 0.05 * 1.0) / 0.60
        self.assertAlmostEqual(sub.total, round(expected, 3), places=2)
        self.assertGreater(sub.total, 0.80)

    def test_compound_color_matches_primary_not_accent(self):
        # "Black with red Indian design": primary colour is BLACK. A fully-red
        # product must NOT score a perfect colour match on the accent word.
        q = ClothingItem(id=11, category="Handbag", color="Black with red Indian design", confidence=1.0)
        red_bag = Product(title="SYGA Women Casual Red Genuine Leather Wallet", brand="SYGA",
                          price=166, url="https://f/1", image_url="i", marketplace="Flipkart")
        black_bag = Product(title="Women Black Leather Sling Bag with red embroidery", brand="X",
                            price=200, url="https://f/2", image_url="i", marketplace="Flipkart")
        red_sub = calculate_fars_score(q, red_bag, visual_sim_score=0.6)
        black_sub = calculate_fars_score(q, black_bag, visual_sim_score=0.6)
        self.assertLess(red_sub.color, 0.7)      # accent-only red is not a colour match
        self.assertEqual(black_sub.color, 1.0)   # primary black matches

    def test_rust_orange_primary(self):
        q = ClothingItem(id=12, category="Kurti", color="Rust Orange with white embroidery", confidence=1.0)
        orange = Product(title="Women Rust Orange Cotton Kurti", brand="X", price=800,
                         url="https://a/1", image_url="i", marketplace="Amazon")
        white = Product(title="Women White Cotton Kurti", brand="Y", price=800,
                        url="https://a/2", image_url="i", marketplace="Amazon")
        self.assertEqual(calculate_fars_score(q, orange, visual_sim_score=0.6).color, 1.0)
        self.assertLess(calculate_fars_score(q, white, visual_sim_score=0.6).color, 0.7)

    def test_design_words_stripped_and_understood(self):
        from app.tools.ranking.fars import split_color, clean_color, base_color_family, pattern_from_text
        # colour stays a pure colour; design word becomes a pattern
        p, s = split_color("off white with dark blue patterns")
        self.assertEqual(clean_color(p), "off white")
        self.assertEqual(base_color_family(p), "white")
        self.assertEqual(pattern_from_text("off white with dark blue patterns"), "Printed")
        self.assertEqual(pattern_from_text("rust orange with white embroidery"), "Embroidered")

        # A white (base) product matches an "off white with dark blue patterns" query
        q = ClothingItem(id=13, category="Kurti", color="Off white with dark blue patterns", confidence=1.0)
        offwhite = Product(title="Women Off White Printed Cotton Kurti", brand="X", price=800,
                           url="https://a/3", image_url="i", marketplace="Amazon")
        blue = Product(title="Women Dark Blue Solid Kurti", brand="Y", price=800,
                       url="https://a/4", image_url="i", marketplace="Amazon")
        self.assertEqual(calculate_fars_score(q, offwhite, visual_sim_score=0.6).color, 1.0)
        self.assertLess(calculate_fars_score(q, blue, visual_sim_score=0.6).color, 0.7)

    def test_price_constraint_parsing_and_gate(self):
        from app.tools.ranking.fars import parse_price_constraint, price_within
        pc = parse_price_constraint("find a red kurti strictly below 500")
        self.assertEqual(pc["max"], 500.0)
        self.assertTrue(pc["exclusive_max"])
        self.assertTrue(price_within(499, pc))
        self.assertFalse(price_within(500, pc))   # strict: 500 excluded
        self.assertFalse(price_within(650, pc))
        self.assertTrue(price_within(0, pc))       # unknown price kept

        self.assertEqual(parse_price_constraint("under 800")["max"], 800.0)
        self.assertFalse(parse_price_constraint("under 800")["exclusive_max"])
        rng = parse_price_constraint("between 400 and 900")
        self.assertEqual((rng["min"], rng["max"]), (400.0, 900.0))
        self.assertEqual(parse_price_constraint("at least 2k")["min"], 2000.0)
        self.assertEqual(parse_price_constraint("around 600")["target"], 600.0)
        self.assertIsNone(parse_price_constraint("a nice blue dress"))

    def test_beige_is_not_brown(self):
        # A beige query must NOT score a dark-brown product at 100%.
        q = ClothingItem(id=14, category="Heels", color="Beige", confidence=1.0)
        brown = Product(title="Theater Women Brown Suede Mary Jane Heels", brand="Theater",
                        price=2542, url="https://f/h1", image_url="i", marketplace="Flipkart")
        beige = Product(title="Women Beige Block Heels", brand="X",
                        price=900, url="https://f/h2", image_url="i", marketplace="Flipkart")
        self.assertLess(calculate_fars_score(q, brown, visual_sim_score=0.6).color, 0.7)
        self.assertEqual(calculate_fars_score(q, beige, visual_sim_score=0.6).color, 1.0)

    def test_base_family_is_strong_not_perfect(self):
        # "Off white" query, product only says "white" -> strong (0.8), not 1.0.
        q = ClothingItem(id=15, category="Kurti", color="Off white", confidence=1.0)
        white = Product(title="Women White Cotton Kurti", brand="X", price=700,
                        url="https://a/w", image_url="i", marketplace="Amazon")
        self.assertEqual(calculate_fars_score(q, white, visual_sim_score=0.6).color, 0.8)

    def test_sea_green_and_white_with_patterns(self):
        from app.tools.ranking.fars import split_color, base_color_family, pattern_from_text
        self.assertEqual(base_color_family("sea green"), "green")
        p, s = split_color("white with blue design patterns")
        self.assertEqual(p, "white")
        self.assertEqual(base_color_family(p), "white")
        self.assertEqual(pattern_from_text("white with blue design patterns"), "Printed")
        # sea-green query matches a green product, not a blue one
        q = ClothingItem(id=16, category="Top", color="Sea Green", confidence=1.0)
        green = Product(title="Women Sea Green Balloon Sleeve Top", brand="X", price=248,
                        url="https://f/g", image_url="i", marketplace="Flipkart")
        blue = Product(title="Women Blue Solid Top", brand="Y", price=209,
                       url="https://f/b", image_url="i", marketplace="Flipkart")
        self.assertEqual(calculate_fars_score(q, green, visual_sim_score=0.6).color, 1.0)
        self.assertLess(calculate_fars_score(q, blue, visual_sim_score=0.6).color, 0.7)

    def test_two_tone_colour_requires_both(self):
        from app.tools.ranking.fars import requested_color_families
        self.assertEqual(requested_color_families("brown with white"), ["brown", "white"])
        self.assertEqual(requested_color_families("brown and white"), ["brown", "white"])
        # a design accent is NOT a second colour
        self.assertEqual(requested_color_families("black with red design"), ["black"])
        q = ClothingItem(id=17, category="Shoes", color="brown and white", gender="Men", confidence=1.0)
        two = Product(title="Men Brown and White Casual Sneakers", brand="X", price=999,
                      url="https://f/s1", image_url="i", marketplace="Flipkart")
        solid = Product(title="Men Brown Leather Shoes", brand="Y", price=999,
                        url="https://f/s2", image_url="i", marketplace="Flipkart")
        self.assertEqual(calculate_fars_score(q, two, visual_sim_score=0.6).color, 1.0)
        both = calculate_fars_score(q, solid, visual_sim_score=0.6).color
        self.assertGreater(both, 0.3)   # brown present
        self.assertLess(both, 0.8)      # but white missing -> not a full match

    def test_two_tone_detected_from_product_image(self):
        import io as _io
        from PIL import Image
        def two_tone_jpg():
            im = Image.new("RGB", (120, 120), (110, 70, 40))  # brown
            for y in range(120):
                for x in range(60, 120):
                    im.putpixel((x, y), (240, 240, 240))       # white half
            b = _io.BytesIO(); im.save(b, format="JPEG"); return b.getvalue()
        def solid_jpg(c):
            b = _io.BytesIO(); Image.new("RGB", (120, 120), c).save(b, format="JPEG"); return b.getvalue()

        q = ClothingItem(id=18, category="Shoes", color="brown and white", gender="Men", confidence=1.0)
        # title names only brown -> the image must supply the 'white' evidence
        p = Product(title="Men Brown Casual Shoes", brand="X", price=999,
                    url="https://f/tt", image_url="i", marketplace="Flipkart")
        two = calculate_fars_score(q, p, visual_sim_score=0.6, product_bytes=two_tone_jpg()).color
        solid = calculate_fars_score(q, p, visual_sim_score=0.6, product_bytes=solid_jpg((110, 70, 40))).color
        self.assertGreaterEqual(two, 0.9)     # both colours seen in the photo
        self.assertLess(solid, 0.7)           # only brown seen
        self.assertGreater(two, solid)

    # ------------------------------------------------------------------ #
    # Scoring-integrity regressions.
    #
    # The scorer used to let ONE number (visual_sim_score) drive four of the
    # seven components — visual, colour, pattern and fit, i.e. 75% of the
    # weight — via `max(component, visual_sim_score)` overrides gated on hard
    # 0.80 / 0.85 thresholds. The total was then largely the same evidence
    # counted repeatedly, and it moved in steps: 0.84 -> 0.85 on the visual
    # score moved the total 0.640 -> 0.872. These tests pin the fix.
    # ------------------------------------------------------------------ #

    SILENT_QUERY = dict(
        id=20, category="Kurta Set", color="Rust Orange",
        fabric="Cotton", pattern="Printed", fit="Anarkali", confidence=1.0
    )

    def _silent_product(self, title="Some Ethnic Kurta Set for ladies"):
        """A listing whose text supports NONE of the query attributes."""
        return Product(title=title, brand="X", price=1200.0,
                       url="https://a/silent", image_url="i", marketplace="Amazon")

    def test_visual_score_does_not_substitute_for_attributes(self):
        # A confident visual match on a listing that names no colour, fabric,
        # pattern or silhouette must NOT manufacture high sub-scores for them.
        q = ClothingItem(**self.SILENT_QUERY)
        sub = calculate_fars_score(q, self._silent_product(),
                                  visual_sim_score=0.95, visual_verified=True)
        self.assertEqual(sub.visual, 0.95)
        self.assertLess(sub.color, 0.9, "visual score leaked into colour")
        self.assertLess(sub.pattern, 0.9, "visual score leaked into pattern")
        self.assertLess(sub.fit, 0.9, "visual score leaked into fit")
        # And the total must not approach the visual score's own value by
        # counting it four times over.
        self.assertLess(sub.total, 0.88)

    def test_no_cliff_in_response_to_visual_score(self):
        # The total must respond smoothly to the visual score. Previously the
        # 0.80 and 0.85 gates made this discontinuous.
        q = ClothingItem(**self.SILENT_QUERY)
        p = self._silent_product()

        def total(v):
            return calculate_fars_score(q, p, visual_sim_score=v,
                                        visual_verified=True).total

        for lo, hi in ((0.79, 0.80), (0.84, 0.85), (0.849, 0.851)):
            jump = abs(total(hi) - total(lo))
            self.assertLess(
                jump, 0.05,
                f"discontinuity between visual {lo} and {hi}: total jumped {jump:.3f}"
            )
        # Still monotonic — a better visual match must not score worse.
        totals = [total(v) for v in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)]
        self.assertEqual(totals, sorted(totals))

    def test_verified_flag_alone_does_not_change_the_total(self):
        # visual_verified says WHERE the visual score came from. On its own it
        # must not be worth points; it only tunes trust in the RGB colour valve,
        # which needs both images to fire.
        q = ClothingItem(**self.SILENT_QUERY)
        p = self._silent_product()
        a = calculate_fars_score(q, p, visual_sim_score=0.85, visual_verified=True).total
        b = calculate_fars_score(q, p, visual_sim_score=0.85, visual_verified=False).total
        self.assertEqual(a, b)

    def test_silent_colour_is_unassessable_not_a_mismatch(self):
        # "The seller never said what colour it is" must not be scored the same
        # as "the seller says it's navy and we asked for rust orange".
        q = ClothingItem(**self.SILENT_QUERY)
        silent = calculate_fars_score(q, self._silent_product(), visual_sim_score=0.92)
        stated_wrong = calculate_fars_score(
            q,
            self._silent_product("Women Navy Blue Anarkali Kurta Pant Dupatta Set"),
            visual_sim_score=0.92,
        )
        self.assertGreater(silent.total, stated_wrong.total)

    def test_stated_wrong_colour_is_not_rescued_by_a_strong_visual(self):
        # A near-identical visual judgment must not override a colour the
        # product explicitly states and that we explicitly did not ask for.
        q = ClothingItem(**self.SILENT_QUERY)
        wrong = Product(title="Women Navy Blue Anarkali Kurta Pant Dupatta Set",
                        brand="Y", price=1299.0, url="https://a/wrong",
                        image_url="i", marketplace="Amazon")
        sub = calculate_fars_score(q, wrong, visual_sim_score=0.95, visual_verified=True)
        self.assertEqual(sub.color, 0.0)
        self.assertLess(sub.total, 0.80)

    def test_component_weights_sum_to_one(self):
        # Now that the weights are named rather than inline literals, this is
        # checkable. If they don't sum to 1.0 the renormalization still produces a
        # 0..1 total, so a typo here would be silent — the score would just mean
        # something slightly different than documented.
        from app.tools.ranking import fars as f
        total = (f.W_VISUAL + f.W_COLOR + f.W_FABRIC + f.W_PATTERN
                 + f.W_FIT + f.W_PRICE + f.W_AVAILABILITY)
        self.assertAlmostEqual(total, 1.0, places=9)

    def test_text_fallback_weights_sum_to_one(self):
        from app.planner import worker as w
        self.assertAlmostEqual(
            w.TEXT_FALLBACK_W_COLOR + w.TEXT_FALLBACK_W_FABRIC + w.TEXT_FALLBACK_W_PATTERN,
            1.0, places=9)

    def test_unseen_listings_cannot_outrank_seen_ones(self):
        # The ordering invariant the visual caps exist to enforce: a text-only
        # estimate must stay below what a real image comparison produces.
        from app.planner import worker as w
        self.assertLess(w.VISUAL_CAP_NO_IMAGE, w.VISUAL_CAP_UNSCORED)
        self.assertLess(w.VISUAL_CAP_UNSCORED, w.VISUAL_VERIFIED_MIN)

    def test_no_target_price(self):
        product = Product(
            title="Women Lavender Cotton Kurti",
            brand="Anouk",
            price=1200.0,
            url="https://example.com/p4",
            image_url="https://example.com/img4",
            marketplace="Myntra"
        )
        
        sub_scores = calculate_fars_score(
            query_item=self.query_item,
            product=product,
            visual_sim_score=0.80,
            target_price=None
        )
        
        # Without target price, price score should default to 1.0
        self.assertEqual(sub_scores.price, 1.0)

if __name__ == "__main__":
    unittest.main()
