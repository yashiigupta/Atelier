"""
Tests for text -> outfit decomposition.

This is the whole text-only search path, and it became load-bearing when the
planner's hint-only branch was added (before that, POSTing just a `hint` to
/api/search/stream returned a 500). It is a deterministic parser, so it is cheap
to test thoroughly — and it had no tests at all.

Writing these found four real defects, each now fixed and pinned below:

  A. "anarkali kurta set" matched TWO same-category anchors, so one garment became
     two identical items — two workers, double the scraping, duplicate results.
     merge_coordinated_sets() does not rescue it (it groups a top with a bottom,
     not a category with itself).
  B. Gender was read from the text BEFORE the noun only, so the very common
     "sneakers for men" parsed as Women.
  C. The gender patterns missed plural/possessive forms, so "mens sneakers" also
     fell through to the Women default (\\bmen\\b does not match "mens").
  D. The text BETWEEN two garment nouns was handed to BOTH of them — as the
     earlier one's `post` and the later one's `pre` — so attributes bled in both
     directions: "a t-shirt and blue jeans" reported a BLUE t-shirt, inventing a
     colour the shopper never asked for. Colour is 20% of FARS and shapes the
     query, so the search then hunted for a blue t-shirt.

B, C and D matter more than they look: gender is a HARD filter downstream —
calculate_fars_score returns 0.0 on a mismatch — so a men's request parsed as
Women eliminates every correct result and the search returns nothing usable.
"""

import unittest

from app.tools.vision.text_decompose import (
    CATEGORY_KEYWORDS, decompose_text_local, looks_like_outfit_text,
)


def _cats(text):
    return [i.category for i in decompose_text_local(text)]


def _one(text):
    """Parse text expected to yield exactly one item."""
    items = decompose_text_local(text)
    assert len(items) == 1, f"expected 1 item, got {[i.category for i in items]}"
    return items[0]


class TestCategoryDetection(unittest.TestCase):
    def test_longer_keywords_win_over_shorter_ones(self):
        # "t-shirt" must not be read as "shirt", nor "kurta set" as "kurta".
        self.assertEqual(_cats("a white t-shirt"), ["T-shirt"])
        self.assertEqual(_cats("a blue kurta set"), ["Kurta Set"])
        self.assertEqual(_cats("a crop top"), ["Top"])

    def test_common_spelling_variants_map_to_one_category(self):
        for text in ("a tshirt", "a t shirt", "a t-shirt", "a tee"):
            self.assertEqual(_cats(text), ["T-shirt"], text)
        for text in ("a saree", "a sari"):
            self.assertEqual(_cats(text), ["Saree"], text)
        for text in ("co-ord set", "coord set", "a co ord"):
            self.assertEqual(_cats(text), ["Co-ord Set"], text)

    def test_multiple_garments_are_separated_in_order(self):
        self.assertEqual(_cats("a kurti and jeans and heels"),
                         ["Kurti", "Jeans", "Heels"])

    def test_ids_are_sequential_from_one(self):
        items = decompose_text_local("a kurti and jeans and heels")
        self.assertEqual([i.id for i in items], [1, 2, 3])

    def test_no_garment_words_yields_nothing(self):
        # The caller surfaces "I couldn't identify any clothing items" rather than
        # searching for something it invented.
        for text in ("just something nice", "hello", "under 2000 rupees"):
            self.assertEqual(decompose_text_local(text), [], text)

    def test_empty_and_none_input_are_safe(self):
        self.assertEqual(decompose_text_local(""), [])
        self.assertEqual(decompose_text_local("   "), [])
        self.assertEqual(decompose_text_local(None), [])

    def test_substrings_of_other_words_do_not_match(self):
        # Word boundaries matter: "shirtless", "topic", "bagel" are not garments.
        self.assertEqual(decompose_text_local("a topic about shirtless bagels"), [])

    def test_category_keywords_are_ordered_longest_first(self):
        # The greedy anchor scan depends on this ordering; a reordering that put
        # "shirt" before "t-shirt" would silently mis-categorise every tee.
        for shorter, longer in (("shirt", "t-shirt"), ("kurta", "kurta set"),
                                ("top", "crop top"), ("bag", "handbag")):
            keys = [k for k, _ in CATEGORY_KEYWORDS]
            self.assertLess(keys.index(longer), keys.index(shorter),
                            f"'{longer}' must be matched before '{shorter}'")


class TestOneGarmentNamedTwice(unittest.TestCase):
    """Defect A. Two same-category anchors with nothing between them describe one
    garment, not two."""

    def test_anarkali_kurta_set_is_a_single_item(self):
        items = decompose_text_local("women rust orange anarkali kurta set with dupatta")
        self.assertEqual([i.category for i in items], ["Kurta Set", "Dupatta"])

    def test_attributes_survive_the_collapse(self):
        item = decompose_text_local("women rust orange anarkali kurta set")[0]
        self.assertEqual(item.category, "Kurta Set")
        self.assertEqual(item.color, "rust orange")

    def test_genuinely_repeated_categories_stay_separate(self):
        # The guard must not over-collapse: a separator means two garments.
        items = decompose_text_local("a black kurti and a white kurti")
        self.assertEqual([i.category for i in items], ["Kurti", "Kurti"])
        self.assertEqual([i.color for i in items], ["black", "white"])

    def test_separator_words_keep_items_apart(self):
        for sep in ("and", "with", "plus"):
            items = decompose_text_local(f"a kurti {sep} a kurta")
            self.assertEqual(len(items), 2, f"separator '{sep}' should split")


class TestGender(unittest.TestCase):
    """Defects B and C. Gender is a hard filter, so an error here returns nothing
    usable rather than something slightly wrong."""

    def test_gender_before_the_noun(self):
        self.assertEqual(_one("men's white t-shirt").gender, "Men")
        self.assertEqual(_one("women's blue kurti").gender, "Women")

    def test_gender_after_the_noun(self):
        # "sneakers for men" is how people actually type it.
        self.assertEqual(_one("brown and white sneakers for men").gender, "Men")
        self.assertEqual(_one("a kurti for women").gender, "Women")

    def test_plural_and_possessive_forms(self):
        for text in ("mens sneakers", "men's sneakers", "gents shoes",
                     "boys t-shirt", "male shoes"):
            self.assertEqual(_one(text).gender, "Men", text)
        for text in ("womens kurti", "women's kurti", "ladies handbag",
                     "girls dress", "female shoes"):
            self.assertEqual(_one(text).gender, "Women", text)

    def test_unisex_wins_over_either(self):
        self.assertEqual(_one("unisex white tee").gender, "Unisex")
        self.assertEqual(_one("unisex mens tee").gender, "Unisex")

    def test_sentence_gender_applies_to_every_item(self):
        # Stated once, after the last noun — it must reach the first item too.
        items = decompose_text_local("a kurti and jeans for men")
        self.assertEqual([i.gender for i in items], ["Men", "Men"])

    def test_default_is_women_when_unstated(self):
        # Documented default, not an accident: the catalogue skews women's wear.
        self.assertEqual(_one("a blue kurti").gender, "Women")

    def test_gender_does_not_leak_from_a_neighbouring_item(self):
        # "for men" is bound to the shirt's window, so a following women's item
        # must not inherit it.
        items = decompose_text_local("a shirt for men and a kurti for women")
        self.assertEqual([(i.category, i.gender) for i in items],
                         [("Shirt", "Men"), ("Kurti", "Women")])


class TestColour(unittest.TestCase):
    def test_simple_colour(self):
        self.assertEqual(_one("a red dress").color, "red")

    def test_modifier_is_kept_with_the_colour(self):
        self.assertEqual(_one("a light blue shirt").color, "light blue")
        self.assertEqual(_one("an off white kurti").color, "off white")
        self.assertEqual(_one("a dark green top").color, "dark green")

    def test_two_tone_requests_keep_both_colours(self):
        # The ranker uses both to score genuinely two-tone products.
        self.assertEqual(_one("brown and white shoes").color, "brown and white")

    def test_multi_word_colour_beats_its_own_substring(self):
        # "sea green" must not collapse to "green".
        self.assertEqual(_one("a sea green top").color, "sea green")

    def test_same_family_is_not_repeated(self):
        # "navy blue" is one colour family; emitting "navy and blue" would make
        # the ranker look for a two-tone garment.
        self.assertNotIn(" and ", _one("a navy blue shirt").color)

    def test_colour_after_the_noun_is_used_when_none_precedes(self):
        self.assertEqual(_one("a dress in black").color, "black")

    def test_missing_colour_is_empty_not_invented(self):
        self.assertEqual(_one("a kurti").color, "")

    def test_colours_belong_to_their_own_garment(self):
        items = decompose_text_local("a white t-shirt and blue jeans")
        self.assertEqual([i.color for i in items], ["white", "blue"])

    def test_a_colourless_item_does_not_borrow_the_next_ones_colour(self):
        # The leak path that the previous test misses: colour falls back to the
        # POST window when nothing precedes the noun, so an untrimmed post let
        # "a t-shirt and blue jeans" report a blue t-shirt.
        items = decompose_text_local("a t-shirt and blue jeans")
        self.assertEqual([(i.category, i.color) for i in items],
                         [("T-shirt", ""), ("Jeans", "blue")])

    def test_a_colourless_item_does_not_borrow_a_later_fabric_either(self):
        items = decompose_text_local("a kurti and cotton jeans")
        self.assertEqual([(i.category, i.fabric) for i in items],
                         [("Kurti", None), ("Jeans", "cotton")])


class TestAttributes(unittest.TestCase):
    def test_fit_is_detected_and_title_cased(self):
        self.assertEqual(_one("straight fit jeans").fit, "Straight")
        self.assertEqual(_one("a bodycon dress").fit, "Bodycon")

    def test_fabric_is_detected(self):
        self.assertEqual(_one("a cotton kurti").fabric, "cotton")
        self.assertEqual(_one("a silk saree").fabric, "silk")

    def test_pattern_is_derived_from_design_words(self):
        self.assertEqual(_one("an embroidered kurti").pattern, "Embroidered")
        self.assertEqual(_one("a floral dress").pattern, "Floral")
        # "with dark blue patterns" -> Printed, and the colour stays a colour.
        item = _one("off white kurti with dark blue patterns")
        self.assertEqual(item.pattern, "Printed")
        self.assertEqual(item.color, "off white")

    def test_graphic_cues_after_the_noun_imply_a_print(self):
        self.assertEqual(_one("a t-shirt with japanese text").pattern, "Printed")

    def test_unstated_attributes_are_none_not_guessed(self):
        item = _one("a kurti")
        self.assertIsNone(item.fit)
        self.assertIsNone(item.fabric)
        self.assertIsNone(item.pattern)
        self.assertIsNone(item.keywords)

    def test_confidence_marks_this_as_a_weak_local_parse(self):
        # Lower than the VLM path, so downstream can tell them apart.
        self.assertLess(_one("a kurti").confidence, 1.0)

    def test_no_bounding_box_from_text(self):
        self.assertIsNone(_one("a kurti").bounding_box)


class TestKeywords(unittest.TestCase):
    """Distinctive words marketplace search understands directly — these drive
    the strongest query variant, so they matter more than their size suggests."""

    def test_graphic_keywords_are_captured(self):
        self.assertEqual(_one("a t-shirt with japanese text").keywords, "japanese text")

    def test_keywords_come_only_from_after_the_noun(self):
        # Otherwise they leak onto the following garment.
        items = decompose_text_local(
            "a t-shirt with japanese text and light blue jeans")
        self.assertEqual(items[0].keywords, "japanese text")
        self.assertIsNone(items[1].keywords)

    def test_other_distinctive_words(self):
        self.assertIn("anime", _one("a tee with anime characters").keywords)
        self.assertIn("camo", _one("shorts with camo print").keywords)

    def test_keywords_are_deduplicated(self):
        kw = _one("a tee with japanese text and japanese lettering").keywords
        self.assertEqual(len(kw.split()), len(set(kw.split())))


class TestRealisticRequests(unittest.TestCase):
    """End-to-end shapes taken from the project's own examples."""

    def test_the_module_docstring_example(self):
        items = decompose_text_local(
            "a men's white t-shirt with japanese text and a light blue straight "
            "fit jeans with brown and white shoes")
        self.assertEqual([i.category for i in items], ["T-shirt", "Jeans", "Shoes"])

        tee, jeans, shoes = items
        self.assertEqual((tee.color, tee.gender, tee.pattern), ("white", "Men", "Printed"))
        self.assertEqual(tee.keywords, "japanese text")
        self.assertEqual((jeans.color, jeans.fit), ("light blue", "Straight"))
        self.assertEqual(shoes.color, "brown and white")

    def test_indian_ethnic_request(self):
        items = decompose_text_local(
            "women rust orange cotton anarkali kurta set with dupatta")
        self.assertEqual([i.category for i in items], ["Kurta Set", "Dupatta"])
        self.assertEqual(items[0].color, "rust orange")
        self.assertEqual(items[0].fabric, "cotton")

    def test_footwear_only_request(self):
        item = _one("red block heels for women")
        self.assertEqual((item.category, item.color, item.gender),
                         ("Heels", "red", "Women"))

    def test_a_price_hint_does_not_become_a_garment(self):
        # Budgets are parsed separately by parse_price_constraint.
        self.assertEqual(_cats("a black dress under 2000"), ["Dress"])


class TestOutfitTextHeuristic(unittest.TestCase):
    def test_detects_garment_mentions(self):
        self.assertTrue(looks_like_outfit_text("a white t-shirt"))
        self.assertTrue(looks_like_outfit_text("KURTA SET"))

    def test_rejects_non_garment_text(self):
        self.assertFalse(looks_like_outfit_text("hello there"))
        self.assertFalse(looks_like_outfit_text(""))
        self.assertFalse(looks_like_outfit_text(None))

    def test_agrees_with_the_parser(self):
        # If this says yes, the parser must produce something, and vice versa —
        # otherwise a caller gating on it would drop valid requests.
        for text in ("a white t-shirt", "kurta set", "red heels",
                     "hello there", "", "under 2000"):
            self.assertEqual(looks_like_outfit_text(text),
                             bool(decompose_text_local(text)), text)


if __name__ == "__main__":
    unittest.main()
