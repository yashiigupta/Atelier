"""
Text -> outfit decomposition (no image required).

Breaks a free-text request like
  "a men's white t-shirt with japanese text and a light blue straight fit
   jeans with brown and white shoes"
into independent items:
  [T-shirt / white / Men / Printed, Jeans / light blue / straight, Shoes / brown]

Used for the chat's text-only path. A VLM does this best; this local
parser is the zero-dependency fallback and is deterministic + fast.
"""

import re
from typing import List, Optional

from app.schemas.fashion import ClothingItem
from app.tools.ranking.fars import COLOR_SYNONYMS, pattern_from_text, split_color, base_color_family

# Longer phrases first so "t-shirt" wins over "shirt", "kurta set" over "kurta".
CATEGORY_KEYWORDS = [
    ("kurta set", "Kurta Set"), ("kurti set", "Kurta Set"), ("anarkali", "Kurta Set"),
    ("co-ord set", "Co-ord Set"), ("co-ord", "Co-ord Set"), ("coord", "Co-ord Set"), ("co ord", "Co-ord Set"),
    ("t-shirt", "T-shirt"), ("tshirt", "T-shirt"), ("t shirt", "T-shirt"), ("tee", "T-shirt"),
    ("shirt", "Shirt"),
    ("jeans", "Jeans"), ("denim", "Jeans"),
    ("palazzo", "Palazzo"), ("salwar", "Salwar"), ("churidar", "Churidar"),
    ("trousers", "Trousers"), ("trouser", "Trousers"), ("chinos", "Trousers"), ("pants", "Trousers"), ("pant", "Trousers"),
    ("kurti", "Kurti"), ("kurta", "Kurti"),
    ("saree", "Saree"), ("sari", "Saree"),
    ("lehenga", "Lehenga"),
    ("dupatta", "Dupatta"), ("stole", "Dupatta"),
    ("gown", "Dress"), ("dress", "Dress"), ("frock", "Dress"),
    ("sneakers", "Sneakers"), ("sneaker", "Sneakers"),
    ("heels", "Heels"), ("heel", "Heels"), ("stiletto", "Heels"), ("pumps", "Heels"),
    ("sandals", "Sandals"), ("sandal", "Sandals"), ("flip flop", "Sandals"), ("slippers", "Sandals"),
    ("loafers", "Loafers"), ("loafer", "Loafers"),
    ("shoes", "Shoes"), ("shoe", "Shoes"), ("footwear", "Shoes"),
    ("handbag", "Handbag"), ("hand bag", "Handbag"), ("clutch", "Handbag"), ("sling bag", "Handbag"), ("purse", "Handbag"), ("bag", "Handbag"),
    ("jacket", "Jacket"), ("blazer", "Jacket"), ("coat", "Jacket"),
    ("skirt", "Skirt"), ("shorts", "Shorts"),
    ("crop top", "Top"), ("blouse", "Top"), ("top", "Top"),
    ("cap", "Hat"), ("hat", "Hat"), ("bandana", "Bandana"),
    ("watch", "Watch"), ("sunglasses", "Sunglasses"), ("earrings", "Earrings"),
]

_COLOR_MODIFIERS = ("light", "dark", "off", "deep", "pale", "bright", "neon", "dull", "hot", "baby", "dusty")
_FIT_TERMS = ["straight", "slim", "skinny", "regular", "oversized", "relaxed", "bootcut",
              "wide leg", "wide-leg", "bodycon", "flared", "a-line", "fit and flare",
              "high rise", "high waist", "mom", "boyfriend", "tapered"]
_FABRICS = ["cotton", "denim", "silk", "linen", "rayon", "georgette", "leather", "suede",
            "velvet", "wool", "chiffon", "crepe", "satin", "net", "chanderi", "viscose"]
_GRAPHIC_WORDS = ("text", "written", "graphic", "logo", "typography", "letters", "japanese",
                  "korean", "chinese", "slogan", "quote", "printed text", "lettering")

# Gender vocabulary. Includes plural and possessive forms because shoppers write
# "mens shoes" and "womens kurta" far more often than the singular — and
# \bmen\b does not match "mens".
_MEN_RE = re.compile(r"\b(men|mens|man|mans|male|males|boy|boys|gent|gents|gentlemen)\b")
_WOMEN_RE = re.compile(
    r"\b(women|womens|woman|womans|female|females|ladies|lady|ladys|girl|girls)\b")

# Words that mean "this is a DIFFERENT garment" when they sit between two
# mentions of the same category. Used to decide whether "anarkali kurta set" is
# one item (no separator) or "a black kurti and a white kurti" is two.
_ITEM_SEPARATORS = (" and ", " with ", " plus ", ",", "&", "+", " over ", " under ")

# Where one garment's description ends and the next begins. Deliberately a
# SMALLER set than _ITEM_SEPARATORS: "with" attaches a descriptor to the current
# noun ("t-shirt WITH japanese text"), so treating it as a boundary would discard
# the keywords that drive the strongest query variant.
_ATTR_BOUNDARIES = (" and ", ",", " & ", " + ", " plus ")


def _is_colour_conjunction(span: str, idx: int, length: int) -> bool:
    """Is this "and" joining two COLOURS rather than two garments?

    "brown and white shoes" is one two-tone request; "a t-shirt and blue jeans" is
    two garments. Both use the same word, so the neighbours decide: colour tokens
    on each side means it is a colour conjunction. Without this check the
    two-tone colour the ranker relies on gets truncated to its second half."""
    before = span[:idx].strip().split()
    after = span[idx + length:].strip().split()
    if not before or not after:
        return False
    return before[-1] in _COLOR_TOKENS and after[0] in _COLOR_TOKENS


def _first_boundary(span: str):
    """(index, length) of the earliest real attribute boundary, or None.

    Skips "and"s that merely join two colours."""
    best = None
    for sep in _ATTR_BOUNDARIES:
        start = 0
        while True:
            idx = span.find(sep, start)
            if idx == -1:
                break
            if not _is_colour_conjunction(span, idx, len(sep)):
                if best is None or idx < best[0]:
                    best = (idx, len(sep))
                break
            start = idx + len(sep)
    return best


def _own_share(span: str, take: str) -> str:
    """Split the text BETWEEN two garment nouns and return one side's share.

    That span used to be handed to BOTH neighbours — as the earlier noun's `post`
    and the later noun's `pre` — so attributes bled in both directions:
    "a t-shirt and blue jeans" made the t-shirt blue as well, inventing a colour
    the shopper never asked for. Colour is 20% of FARS and shapes the query, so
    the search then hunted for a blue t-shirt.

    Splitting at the first boundary assigns each half to the noun it describes.
    With no boundary the whole span goes to the FOLLOWING noun, because English
    puts modifiers before their noun ("white t-shirt", not "t-shirt white")."""
    found = _first_boundary(span)
    if found is None:
        return span if take == "right" else ""
    idx, length = found
    return span[idx + length:] if take == "right" else span[:idx]

# Build a colour vocabulary from the FARS families (keys + synonyms), longest first.
_COLOR_WORDS = sorted(
    set(list(COLOR_SYNONYMS.keys()) + [s for syns in COLOR_SYNONYMS.values() for s in syns]),
    key=lambda w: -len(w),
)

# Individual tokens that can appear in a colour phrase, including modifiers, so
# "light blue and dark green" is recognised as a colour conjunction.
_COLOR_TOKENS = {tok for w in _COLOR_WORDS for tok in w.split()} | set(_COLOR_MODIFIERS)


def looks_like_outfit_text(text: str) -> bool:
    t = (text or "").lower()
    return any(re.search(r"\b" + re.escape(kw) + r"\b", t) for kw, _ in CATEGORY_KEYWORDS)


def _find_category_anchors(t: str):
    spans = []
    for kw, cat in CATEGORY_KEYWORDS:
        for m in re.finditer(r"\b" + re.escape(kw) + r"\b", t):
            spans.append((m.start(), m.end(), cat, kw))
    # Greedy non-overlapping selection, earliest start then longest keyword.
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    chosen, last_end = [], -1
    for s in spans:
        if s[0] >= last_end:
            chosen.append(s)
            last_end = s[1]
    chosen.sort(key=lambda s: s[0])
    return _collapse_same_category(chosen, t)


def _collapse_same_category(anchors, t: str):
    """Merge consecutive anchors of the SAME category that describe one garment.

    "anarkali kurta set" matches both "anarkali" -> Kurta Set and "kurta set" ->
    Kurta Set as separate non-overlapping anchors, so ONE garment produced TWO
    identical items — two workers, twice the scraping, duplicate results. The
    downstream merge_coordinated_sets() does not rescue it, because that only
    groups a top with its bottom, not a category with itself.

    A separator word between the two mentions means they really are different
    garments ("a black kurti AND a white kurti"), so only gaps without one are
    collapsed. The merged anchor spans from the first start to the last end, so
    the attribute windows either side stay correct."""
    if len(anchors) < 2:
        return anchors
    merged = [anchors[0]]
    for cur in anchors[1:]:
        prev = merged[-1]
        gap = t[prev[1]:cur[0]]
        same_category = prev[2] == cur[2]
        separated = any(sep in gap for sep in _ITEM_SEPARATORS)
        if same_category and not separated:
            # One garment named twice — widen the previous span to cover both.
            merged[-1] = (prev[0], cur[1], prev[2], f"{prev[3]} {cur[3]}")
        else:
            merged.append(cur)
    return merged


def _extract_colors(seg: str) -> str:
    """Collect ALL distinct colours in a segment, in order, joined with 'and'.
    'brown and white' -> 'brown and white'; 'off white' -> 'off white'."""
    matches = []
    for w in _COLOR_WORDS:
        for m in re.finditer(r"\b" + re.escape(w) + r"\b", seg):
            matches.append((m.start(), m.end(), w))
    matches.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    phrases, seen_fam, last_end = [], set(), -1
    for start, end, w in matches:
        if start < last_end:
            continue  # overlaps a longer match already taken (e.g. 'sea green' vs 'green')
        fam = base_color_family(w)
        if fam in seen_fam:
            continue
        pre = seg[:start].strip().split()
        phrase = f"{pre[-1]} {w}" if pre and pre[-1] in _COLOR_MODIFIERS else w
        phrases.append(phrase)
        seen_fam.add(fam)
        last_end = end
    return " and ".join(phrases[:3])


def _extract(pre: str, post: str, category: str,
             default_gender: Optional[str] = None) -> ClothingItem:
    # Colour / gender / fit / fabric are described BEFORE the noun; graphic
    # patterns ("with japanese text") usually come AFTER it.
    both = f"{pre} {post}"

    # Gender is a HARD filter downstream — calculate_fars_score returns 0.0 on a
    # mismatch — so getting it wrong silently eliminates every correct result.
    # Two bugs lived here:
    #   * only `pre` was inspected, so the very common "sneakers FOR MEN" was
    #     read as Women;
    #   * the patterns missed plural/possessive forms, so "mens sneakers" also
    #     fell through to the Women default (\bmen\b does not match "mens").
    # Women is checked BEFORE men within each window: "women" contains "men" as a
    # substring, and while \b guards the simple case, phrases like "womenswear"
    # are safer handled by testing the more specific pattern first.
    gender = None
    for window in (pre, post):
        if _WOMEN_RE.search(window):
            gender = "Women"
            break
        if _MEN_RE.search(window):
            gender = "Men"
            break
    if re.search(r"\bunisex\b", both):
        gender = "Unisex"
    if gender is None:
        gender = default_gender or "Women"

    color = _extract_colors(pre) or _extract_colors(post)
    fit = next((f for f in _FIT_TERMS if f in pre), None)
    fabric = next((f for f in _FABRICS if f in both), None)

    # Explicit pattern words can be before or after; graphic-print cues
    # ("with japanese text") only count AFTER the noun so they don't leak onto
    # the next item.
    pattern = pattern_from_text(pre) or pattern_from_text(post)
    if not pattern and any(g in post for g in _GRAPHIC_WORDS):
        pattern = "Printed"

    # Distinctive keywords the marketplace's own search understands (e.g.
    # 'japanese text', 'anime'). Taken from the POST window only ("t-shirt WITH
    # japanese text") so they don't leak onto the next item.
    kw_terms = ["japanese", "korean", "chinese", "anime", "typography", "graphic",
                "slogan", "cartoon", "character", "logo", "camo", "tie dye", "tie-dye", "abstract"]
    found_kw = [w for w in kw_terms if w in post]
    if ("text" in post or "written" in post or "lettering" in post) and \
       any(x in found_kw for x in ("japanese", "korean", "chinese")):
        found_kw = found_kw + ["text"]
    keywords = " ".join(dict.fromkeys(found_kw)) or None

    return ClothingItem(
        id=1, category=category, color=color, fabric=fabric, pattern=pattern,
        fit=(fit.title() if fit else None), gender=gender, confidence=0.6,
        bounding_box=None, keywords=keywords,
    )


def decompose_text_local(text: str) -> List[ClothingItem]:
    """Segment the sentence around garment keywords and extract attributes.
    For each garment noun, words BEFORE it (up to the previous noun) carry
    colour/fit; words AFTER it (up to the next noun) carry graphic patterns."""
    t = " " + (text or "").lower().strip() + " "
    anchors = _find_category_anchors(t)
    if not anchors:
        return []

    # Sentence-level gender, used for any item that states none of its own. A
    # request like "a kurti and jeans for men" mentions the gender once, after the
    # last noun; without this the kurti would default to Women and its hard gender
    # gate would discard every correct result.
    sentence_gender = None
    if re.search(r"\bunisex\b", t):
        sentence_gender = "Unisex"
    elif _WOMEN_RE.search(t):
        sentence_gender = "Women"
    elif _MEN_RE.search(t):
        sentence_gender = "Men"

    items = []
    n = len(anchors)
    for i, (s, e, cat, kw) in enumerate(anchors):
        prev_end = anchors[i - 1][1] if i > 0 else 0
        next_start = anchors[i + 1][0] if i < n - 1 else len(t)

        # A gap that borders another garment is SHARED, so each side takes only
        # its own half. A gap at the start or end of the sentence borders nothing
        # and is taken whole — which is what keeps "brown and white shoes" a
        # two-tone request rather than a white one.
        pre = _own_share(t[prev_end:s], "right") if i > 0 else t[prev_end:s]
        post = _own_share(t[e:next_start], "left") if i < n - 1 else t[e:next_start]

        item = _extract(pre, post, cat, default_gender=sentence_gender)
        item.id = i + 1
        items.append(item)
    return items
