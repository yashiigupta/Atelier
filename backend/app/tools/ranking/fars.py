import re
import io
import math
from typing import Optional, Tuple
from PIL import Image
from app.schemas.fashion import ClothingItem, Product, FARSSubScores

from app.core.logging_config import get_logger

log = get_logger(__name__)

# --------------------------------------------------------------------------- #
# Scoring constants. Named for the same reason as worker.py's: FARS is shown to
# the user as a percentage, so every threshold behind it should be traceable.
# --------------------------------------------------------------------------- #

# Component weights (sum to 1.0). Renormalized over ASSESSABLE components only —
# see calculate_fars_score.
W_VISUAL = 0.35
W_COLOR = 0.20
W_FABRIC = 0.15
W_PATTERN = 0.10
W_FIT = 0.10
W_PRICE = 0.05
W_AVAILABILITY = 0.05

# Colour-match credit levels for a single-colour request.
COLOR_EXACT_PHRASE = 1.00      # the shopper's exact phrase appears ("rust orange")
COLOR_BASE_FAMILY = 0.80       # only the base family appears ("orange")
COLOR_FAMILY_SYNONYM = 0.70    # a synonym appears ("terracotta")

# A colour family counts as "present" in a product photo at this fraction of the
# centre-crop pixels. Low because a two-tone garment's second colour is often a
# trim or panel, not half the frame.
IMAGE_FAMILY_PRESENT_FRACTION = 0.15

# Average-RGB colour valve. Average RGB over a whole image is a crude signal
# (backgrounds, models, shadows all pollute it), so it only ever ACTS on large
# distances, and it is trusted less when a real image comparison disagrees.
# Euclidean distance in 0-255 RGB space; max possible is ~441.
RGB_DIST_FORCE_ZERO = 105.0    # unverified: a gap this big means wrong hue
RGB_DIST_CAP_VERIFIED = 140.0  # verified: only an extreme gap overrides the comparison
RGB_VERIFIED_COLOR_CAP = 0.30  # what colour is capped at when that fires

# Fit/silhouette: a query that states fit terms none of which appear in the
# product text scores this rather than 0 — titles omit silhouette constantly, so
# absence is weak evidence, not proof of mismatch.
FIT_NO_MATCH_FLOOR = 0.20

# Display value for a component that is not assessable. Never reaches the total
# (the applicability flag excludes it); it exists so the API returns something
# neutral-looking rather than a misleading 0.0.
INAPPLICABLE_DISPLAY = 0.50

# Category synonym mappings — a candidate product must textually belong to the
# query category (hard gate) so a sneaker can never be ranked for a jeans query.
CATEGORY_SYNONYMS = {
    "kurta set": ["kurta set", "kurti set", "kurta with", "kurti with", "anarkali", "salwar suit", "suit set", "kurta pant", "kurta palazzo", "kurta & dupatta", "dupatta set", "ethnic set", "kurta, pant"],
    "co-ord set": ["co-ord", "coord set", "co ord", "two piece set", "matching set", "top and bottom"],
    "kurti": ["kurti", "kurta", "tunic"],
    "kurta": ["kurta", "kurti"],
    "jeans": ["jeans", "denim pant", "denims"],
    "trousers": ["trouser", "pant", "chinos", "slacks"],
    "sandals": ["sandal", "flats", "kolhapuri", "slider", "flip flop"],
    "heels": ["heel", "stiletto", "pump", "wedge"],
    "shirt": ["shirt"],
    "t-shirt": ["t-shirt", "tshirt", "tee"],
    "dress": ["dress", "gown", "frock"],
    "saree": ["saree", "sari"],
    "lehenga": ["lehenga", "lehnga", "ghagra"],
    "dupatta": ["dupatta", "stole", "chunni"],
    "sneakers": ["sneaker", "casual shoe", "running shoe", "trainers"],
    "shoes": ["shoe", "sneaker", "loafer", "oxford"],
    "handbag": ["handbag", "bag", "tote", "sling", "satchel", "clutch"],
    "jacket": ["jacket", "blazer", "coat"],
    "sweater": ["sweater", "pullover", "jumper", "turtleneck", "sweatshirt"],
    "skirt": ["skirt"],
    "top": ["top", "blouse", "tank"],
}

def category_matches(category: str, product_text: str) -> bool:
    """Hard relevance gate: the product title/url must contain the query
    category or one of its known synonyms."""
    cat = category.lower().strip()
    text = product_text.lower()

    keywords = CATEGORY_SYNONYMS.get(cat)
    if not keywords:
        # Generic fallback: every significant word of the category must appear
        words = [w for w in re.findall(r"[a-z]+", cat) if len(w) > 2]
        if not words:
            return True
        return all(w in text for w in words)
    return any(k in text for k in keywords)

# Color families. Kept DELIBERATELY narrow: light neutrals (beige/cream) are
# their own families and are NOT merged into brown, so a beige query never
# matches a dark-brown product at 100%. Each family lists only genuinely close
# shades.
COLOR_SYNONYMS = {
    "lavender": ["lilac", "mauve", "orchid", "purple", "violet"],
    "purple": ["violet", "plum", "magenta", "lavender"],
    "blue": ["navy", "indigo", "cobalt", "azure", "denim"],
    "teal": ["turquoise", "cyan", "aqua"],
    "red": ["crimson", "scarlet", "ruby"],
    "maroon": ["burgundy", "wine"],
    "orange": ["rust", "rust orange", "terracotta", "tangerine", "burnt orange", "ochre", "marigold"],
    "brown": ["chocolate", "coffee", "espresso", "mocha", "walnut", "chestnut", "cocoa", "bronze"],
    "beige": ["cream", "tan", "sand", "nude", "oatmeal", "wheat", "khaki", "stone", "fawn", "ecru", "camel", "biscuit"],
    "pink": ["rose", "fuchsia", "salmon", "coral", "blush", "peach"],
    "green": ["olive", "mint", "emerald", "sage", "forest", "lime", "sea green", "bottle green", "moss", "pista", "pistachio"],
    "yellow": ["mustard", "gold", "lemon", "corn"],
    "grey": ["gray", "charcoal", "slate", "ash", "smoke", "graphite"],
    "black": ["jet", "onyx", "ebony", "coal"],
    "white": ["off-white", "off white", "ivory", "pearl", "snow", "chalk"],
}

# Splits a compound colour phrase into (primary, secondary). Shoppers write the
# DOMINANT colour first and describe accents after a connector, e.g.
# "black with red indian design" -> ("black", "red indian design"),
# "rust orange with white embroidery" -> ("rust orange", "white embroidery"),
# "green, blue" -> ("green", "blue"). Matching on the primary prevents an
# accent colour (a fully-red wallet for a black-with-red bag) from scoring high.
_COLOR_SPLIT = re.compile(
    r"\s+with\s+|\s+and\s+|\s*[,&/]\s*|\s+featuring\s+|\s+having\s+|\s+plus\s+", re.I
)


def split_color(color: str):
    c = (color or "").strip()
    if not c:
        return ("", "")
    parts = _COLOR_SPLIT.split(c, maxsplit=1)
    primary = parts[0].strip()
    secondary = parts[1].strip() if len(parts) > 1 else ""
    return (primary, secondary)


# Ornamentation / design words that describe the PRINT or embellishment, not
# the garment's colour. They must be stripped from the colour and, where
# possible, understood as a pattern.
DESIGN_WORDS = {
    "embroidery", "embroidered", "embroidary", "print", "prints", "printed",
    "pattern", "patterns", "patterned", "design", "designs", "motif", "motifs",
    "work", "thread", "threadwork", "sequin", "sequins", "sequined", "zari",
    "mirror", "mirrorwork", "bead", "beads", "beaded", "applique", "woven",
    "block", "detail", "details", "detailing", "accent", "accents",
}

# Map a design word to a normalized, searchable pattern label.
_PATTERN_MAP = [
    ("chikankari", "Chikankari"),
    ("floral", "Floral"),
    ("embroider", "Embroidered"),
    ("stripe", "Striped"),
    ("check", "Checked"),
    ("polka", "Polka Dot"),
    ("sequin", "Embellished"), ("zari", "Embellished"), ("mirror", "Embellished"),
    ("bead", "Embellished"), ("embellish", "Embellished"),
    ("print", "Printed"),
    ("pattern", "Printed"), ("design", "Printed"), ("motif", "Printed"),
    ("woven", "Woven"), ("block", "Block Print"),
]


def clean_color(phrase: str) -> str:
    """Strip design/ornamentation words so a colour token stays a pure colour.
    'off white patterns' -> 'off white', 'rust orange embroidery' -> 'rust orange'."""
    toks = [t for t in re.split(r"\s+", (phrase or "").lower().strip()) if t and t not in DESIGN_WORDS]
    return " ".join(toks).strip()


def pattern_from_text(text: str) -> Optional[str]:
    """Derive a normalized pattern from a free-text colour/design description.
    'white embroidery' -> 'Embroidered', 'dark blue patterns' -> 'Printed'."""
    t = (text or "").lower()
    for needle, label in _PATTERN_MAP:
        if needle in t:
            return label
    return None


# ---------------------------------------------------------------------------
# Budget / price-constraint parsing from free text (the shopper's hint).
# ---------------------------------------------------------------------------
_PRICE_NUM = r"(\d[\d,]*\.?\d*)\s*(k)?"
_CUR = r"(?:₹|rs\.?|inr|rupees?)?\s*"


def _price_amount(numstr: str, k: Optional[str]) -> float:
    v = float(numstr.replace(",", ""))
    if k:
        v *= 1000
    return v


def parse_price_constraint(text: Optional[str]) -> Optional[dict]:
    """Extracts a budget from natural language. Returns a dict with keys
    {min, max, exclusive_max, target} or None. Examples:
      'strictly below 500'      -> max 500, exclusive
      'under ₹800' / 'upto 800' -> max 800 (inclusive for upto/max/within)
      'between 400 and 900'     -> min 400, max 900
      'over 1000' / 'at least 1k' -> min 1000
      'around 600'              -> target 600 (soft)
    """
    if not text:
        return None
    t = text.lower()

    m = re.search(r"between\s*" + _CUR + _PRICE_NUM + r"\s*(?:and|-|to)\s*" + _CUR + _PRICE_NUM, t)
    if m:
        a = _price_amount(m.group(1), m.group(2))
        b = _price_amount(m.group(3), m.group(4))
        return {"min": min(a, b), "max": max(a, b), "exclusive_max": False, "target": None}

    m = re.search(
        r"(strictly\s+below|strictly\s+under|less\s+than|below|under|upto|up\s+to|"
        r"at\s+most|no\s+more\s+than|not\s+more\s+than|within|max(?:imum)?|cheaper\s+than)\s*"
        + _CUR + _PRICE_NUM, t)
    if m:
        kw = m.group(1)
        amt = _price_amount(m.group(2), m.group(3))
        exclusive = any(x in kw for x in ("strictly", "less than", "below", "cheaper"))
        return {"min": None, "max": amt, "exclusive_max": exclusive, "target": None}

    m = re.search(r"(above|over|more\s+than|at\s+least|min(?:imum)?|starting\s+(?:at|from))\s*" + _CUR + _PRICE_NUM, t)
    if m:
        amt = _price_amount(m.group(2), m.group(3))
        return {"min": amt, "max": None, "exclusive_max": False, "target": None}

    m = re.search(r"(around|about|approx(?:imately)?|~|near|roughly)\s*" + _CUR + _PRICE_NUM, t)
    if m:
        amt = _price_amount(m.group(2), m.group(3))
        return {"min": None, "max": None, "exclusive_max": False, "target": amt}

    return None


def price_within(price: float, pc: dict) -> bool:
    """True if a KNOWN price satisfies the constraint. Unknown prices (<=0)
    should be handled by the caller (we keep them, we can't judge)."""
    if price <= 0:
        return True
    mx = pc.get("max")
    if mx is not None:
        if pc.get("exclusive_max") and price >= mx:
            return False
        if not pc.get("exclusive_max") and price > mx:
            return False
    mn = pc.get("min")
    if mn is not None and price < mn:
        return False
    return True


def base_color_family(color_phrase: str) -> str:
    """Reduce a (primary) colour phrase to its search-friendly base family."""
    c = clean_color(color_phrase)
    for key, syns in COLOR_SYNONYMS.items():
        if key in c:
            return key
        for s in syns:
            if s in c:
                return key
    return c


def _has_design_word(text: str) -> bool:
    t = (text or "").lower()
    return any(re.search(r"\b" + re.escape(w) + r"\b", t) for w in DESIGN_WORDS)


def requested_color_families(color_str: str) -> list:
    """Which colour families the shopper actually wants on the GARMENT.
    - primary colour always counts.
    - a secondary colour counts as a REQUIRED second colour only when it is a
      pure colour (e.g. 'brown with white shoes' -> [brown, white]); if the
      secondary carries a design word ('black with red design',
      'off white with blue patterns') the second colour is an accent/print, not
      a garment colour, so only the primary counts."""
    primary_raw, secondary = split_color(color_str)
    fams = []
    p = base_color_family(clean_color(primary_raw or color_str))
    if p:
        fams.append(p)
    if secondary and not _has_design_word(secondary):
        s = base_color_family(clean_color(secondary))
        if s in COLOR_SYNONYMS and s not in fams:
            fams.append(s)
    return fams


def _family_presence(fam: str, p_text: str) -> float:
    """1.0 if the family name is in the product text, 0.7 for a synonym, else 0."""
    if fam and fam in p_text:
        return 1.0
    for s in COLOR_SYNONYMS.get(fam, []):
        if s in p_text:
            return 0.7
    return 0.0


def text_names_a_color(p_text: str) -> bool:
    """Does the product's brand+title name ANY recognizable colour?

    This is the difference between "the seller says it's blue and we wanted
    red" (a real, scoreable mismatch) and "the seller never said what colour it
    is" (not assessable from text). Treating those two cases the same is what
    used to force the scorer to lean on the visual score to rescue silent
    titles — see the applicability note in calculate_fars_score."""
    t = (p_text or "").lower()
    for fam, syns in COLOR_SYNONYMS.items():
        if fam in t:
            return True
        for s in syns:
            if s in t:
                return True
    return False


# Reference RGB per colour family — used to detect which colours actually
# appear in a PRODUCT PHOTO (so two-tone items are found even when the title
# omits the second colour).
_FAMILY_RGB = {
    "white": (240, 240, 240), "black": (25, 25, 25), "grey": (128, 128, 128),
    "red": (200, 30, 30), "maroon": (120, 25, 40), "orange": (222, 110, 30),
    "brown": (110, 70, 40), "beige": (223, 202, 162), "pink": (240, 120, 170),
    "purple": (120, 60, 160), "lavender": (190, 162, 220), "blue": (45, 75, 185),
    "teal": (25, 128, 128), "green": (55, 140, 65), "yellow": (225, 200, 55),
}


def image_family_fractions(img_bytes: bytes, families: list) -> dict:
    """Fraction of the product photo's CENTRE region whose pixels are nearest
    to each requested colour family. Centre-cropping reduces (but doesn't
    eliminate) white-background bias. Returns {family: fraction 0..1}."""
    try:
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((64, 64))
    except Exception:
        return {}
    img = img.crop((13, 13, 51, 51))  # centre ~60%
    px = list(img.getdata())
    if not px:
        return {}
    refs = list(_FAMILY_RGB.items())
    counts = {f: 0 for f in families}
    for (r, g, b) in px:
        best_fam, best_d = None, 1e18
        for fam, (rr, gg, bb) in refs:
            d = (r - rr) ** 2 + (g - gg) ** 2 + (b - bb) ** 2
            if d < best_d:
                best_d, best_fam = d, fam
        if best_fam in counts:
            counts[best_fam] += 1
    n = len(px)
    return {f: counts[f] / n for f in families}

def get_average_rgb(img_bytes: bytes) -> Optional[Tuple[float, float, float]]:
    try:
        img = Image.open(io.BytesIO(img_bytes))
        # Resize to small 32x32 image to get aggregate average color quickly
        img = img.resize((32, 32))
        if img.mode != "RGB":
            img = img.convert("RGB")
        pixels = list(img.getdata())
        r = sum(p[0] for p in pixels) / len(pixels)
        g = sum(p[1] for p in pixels) / len(pixels)
        b = sum(p[2] for p in pixels) / len(pixels)
        return (r, g, b)
    except Exception as e:
        log.debug(f"fars: average-RGB read failed: {e}")
        return None

def calculate_color_distance(rgb1: Tuple[float, float, float], rgb2: Tuple[float, float, float]) -> float:
    return math.sqrt(sum((x - y)**2 for x, y in zip(rgb1, rgb2)))

def calculate_fars_score(
    query_item: ClothingItem,
    product: Product,
    visual_sim_score: float = 0.7,
    target_price: Optional[float] = None,
    crop_bytes: Optional[bytes] = None,
    product_bytes: Optional[bytes] = None,
    visual_verified: bool = False
) -> FARSSubScores:
    """Weighted attribute match score, renormalized over ASSESSABLE components.

    Each component contributes only when we can actually judge it from evidence
    about THAT attribute: the product's text, or its photo's pixels. Components
    we cannot judge are excluded and the remaining weights are renormalized, so
    a silent product title neither penalizes a true match nor inflates a weak
    one. Every piece of evidence is counted exactly once — in particular the
    visual similarity score is confined to the 35% visual component and never
    stands in for colour, pattern or fit.

    visual_verified=True means visual_sim_score came from a real multimodal
    comparison of the two photos (a VLM judgment or a decisive embedding
    cosine) rather than a text heuristic. It is used only to decide how much to
    trust the noisy average-RGB colour valve against that comparison."""
    # 0. Gender Match Check (Contradiction Filter)
    q_gender = getattr(query_item, "gender", "Women")
    if not q_gender:
        q_gender = "Women"
    q_gender_lower = q_gender.lower().strip()
    p_title_lower = product.title.lower()
    p_url_lower = product.url.lower()
    p_text_lower = f"{p_title_lower} {p_url_lower}"
    
    words = re.findall(r'\b\w+\b', p_text_lower)
    gender_mismatch = False
    
    if q_gender_lower == "women":
        if ("men" in words or "mens" in words or "boys" in words or "boy" in words or "man" in words or "male" in words):
            if "women" not in words and "womens" not in words and "girls" not in words and "girl" not in words and "female" not in words:
                gender_mismatch = True
    elif q_gender_lower == "men":
        if ("women" in words or "womens" in words or "girls" in words or "girl" in words or "female" in words or "lady" in words or "ladies" in words):
            if "men" not in words and "mens" not in words and "male" not in words:
                gender_mismatch = True
                
    if gender_mismatch:
        log.debug(f"FARS Safety: Gender mismatch detected for '{product.title}' (Query: {q_gender}). Setting score to 0.0.")
        return FARSSubScores(
            visual=0.0, color=0.0, fabric=0.0, pattern=0.0, fit=0.0, price=0.0, availability=0.0, total=0.0
        )

    # 1. Visual Similarity (35%)
    visual_score = float(visual_sim_score)
    
    # 2. Color Match (20%)
    # Applicability, same rule as fabric/pattern below: a colour mismatch only
    # counts when the product actually TELLS us a colour (in its text or via its
    # photo's pixels). A title that never names a colour is not evidence of a
    # wrong colour, so the component is excluded and the remaining weights
    # renormalize. This replaces the old `visual_verified -> color = 0.9` floor,
    # which rescued silent titles by re-using the visual score (see below).
    color_score = 0.0
    color_applicable = False
    q_color = query_item.color.lower().strip()
    p_title = product.title.lower()
    p_brand = product.brand.lower()
    p_text = f"{p_brand} {p_title}"

    primary_raw, _secondary_color = split_color(q_color)
    primary_color = clean_color(primary_raw or q_color) or (primary_raw or q_color)
    base_color = base_color_family(primary_color)

    fams = requested_color_families(q_color)
    if len(fams) >= 2:
        # Multi-colour request (e.g. "brown with white shoes"). Score from BOTH
        # the title text AND the actual product photo's pixels — so a genuine
        # two-tone item beats a solid one even when its title omits a colour.
        text_score = sum(_family_presence(f, p_text) for f in fams) / len(fams)
        image_score = 0.0
        if product_bytes:
            fr = image_family_fractions(product_bytes, fams)
            if fr:
                # a family is "fully present" at ~15% of the centre pixels
                image_score = sum(min(1.0, fr.get(f, 0.0) / IMAGE_FAMILY_PRESENT_FRACTION) for f in fams) / len(fams)
                color_applicable = True   # the photo's pixels are direct evidence
        color_score = max(text_score, image_score)
        if text_names_a_color(p_text):
            color_applicable = True
    else:
        # Single colour: exact phrase = full; base family named = strong; a
        # family synonym = fair.
        if primary_color and primary_color in p_text:
            color_score = COLOR_EXACT_PHRASE
        elif base_color and base_color in p_text:
            color_score = COLOR_BASE_FAMILY
        else:
            for syn in COLOR_SYNONYMS.get(base_color, []):
                if syn in p_text:
                    color_score = COLOR_FAMILY_SYNONYM
                    break
        # Scoreable either way: the product named a colour (match or mismatch).
        if text_names_a_color(p_text):
            color_applicable = True

    # Dominant color safety valve (local CV validation). Average RGB is noisy
    # (backgrounds), so we act only on LARGE distances:
    #  - not visually verified: a big distance forces color to 0 (kills
    #    false-positive text color matches).
    #  - visually verified: we don't fully trust RGB over a real image
    #    comparison, but an EXTREME distance still caps the color score so a
    #    clearly different-hue garment can't claim a strong color match.
    if crop_bytes and product_bytes:
        rgb_crop = get_average_rgb(crop_bytes)
        rgb_prod = get_average_rgb(product_bytes)
        if rgb_crop and rgb_prod:
            dist = calculate_color_distance(rgb_crop, rgb_prod)
            # A fired valve is positive local-CV evidence of a hue mismatch, so
            # the component becomes assessable even if the title said nothing.
            if not visual_verified and dist > RGB_DIST_FORCE_ZERO:
                log.debug(f"FARS Safety: color distance {dist:.1f} > 105; forcing color score to 0.0.")
                color_score = 0.0
                color_applicable = True
            elif visual_verified and dist > RGB_DIST_CAP_VERIFIED:
                log.debug(f"FARS Safety: color distance {dist:.1f} > 140; capping color score at 0.3 despite visual match.")
                color_score = min(color_score, RGB_VERIFIED_COLOR_CAP)
                color_applicable = True

    if not color_applicable and color_score == 0.0:
        color_score = INAPPLICABLE_DISPLAY   # display only; excluded from the total

    # 3. Fabric Match (15%)
    # Applicability: a component only counts toward the total when we can
    # actually assess it. If the product text never states a fabric we CANNOT
    # judge it, so the component is excluded and the remaining weights are
    # renormalized — instead of dragging every true match down with a 0.5
    # default (the old behaviour that made ~90% unreachable).
    fabric_score = INAPPLICABLE_DISPLAY   # display only; excluded from the total
    fabric_applicable = False
    if query_item.fabric:
        q_fabric = query_item.fabric.lower().strip()
        if q_fabric in p_text:
            fabric_score = 1.0
            fabric_applicable = True
        else:
            common_fabrics = ["cotton", "silk", "denim", "rayon", "polyester", "georgette", "linen", "viscose", "chanderi", "crepe", "leather"]
            if any(fab in p_text for fab in common_fabrics):
                fabric_score = 0.0  # Product names a DIFFERENT fabric — real mismatch
                fabric_applicable = True
            # else: product silent on fabric -> not assessable -> excluded

    # 4. Pattern Match (10%)
    pattern_score = INAPPLICABLE_DISPLAY
    pattern_applicable = False
    if query_item.pattern:
        q_pattern = query_item.pattern.lower().strip()
        # Stem so "Printed" matches "print", "Striped" matches "stripe" etc.
        q_stem = re.sub(r"(ed|s)$", "", q_pattern)
        if q_pattern in p_text or (len(q_stem) > 3 and q_stem in p_text):
            pattern_score = 1.0
            pattern_applicable = True
        else:
            common_patterns = ["solid", "floral", "striped", "chikankari", "printed", "checked", "embellished", "embroidered", "self design"]
            if any(pat in p_text for pat in common_patterns):
                pattern_score = 0.0  # Product names a DIFFERENT pattern — real mismatch
                pattern_applicable = True
            # else: product silent on pattern -> not assessable -> excluded

    # 5. Fit & Silhouette Match (10%)
    fit_score = INAPPLICABLE_DISPLAY
    fit_applicable = False
    fit_elements = []
    if query_item.fit:
        fit_elements.append(query_item.fit.lower().strip())
    if query_item.sleeve:
        fit_elements.append(query_item.sleeve.lower().strip())
    if query_item.neckline:
        fit_elements.append(query_item.neckline.lower().strip())
    if query_item.length:
        fit_elements.append(query_item.length.lower().strip())

    FIT_TERM_SYNONYMS = {
        "three quarter": ["3/4", "three-quarter", "three quarter"],
        "full": ["full sleeve", "long sleeve"],
        "sleeveless": ["sleeveless", "sleevless"],
        "v-neck": ["v-neck", "v neck", "vneck"],
        "round": ["round neck", "round"],
    }

    if fit_elements:
        fit_applicable = True
        matched = 0
        for el in fit_elements:
            terms = FIT_TERM_SYNONYMS.get(el, [el])
            if any(t in p_text for t in terms):
                matched += 1
        fit_score = matched / len(fit_elements)
        if fit_score == 0:
            fit_score = FIT_NO_MATCH_FLOOR
    # else: query has no fit/sleeve/neckline info -> excluded (no free 1.0)

    # NOTE (scoring integrity): there used to be a block here that, when
    # `visual_verified and visual_sim_score >= 0.80`, did
    #     fit_score = max(fit_score, visual_sim_score)
    #     pattern_score = max(pattern_score, visual_sim_score)
    # and forced both components applicable. Together with the old
    # `visual_sim_score >= 0.85 -> color = 0.9` floor, that made ONE number (the
    # visual score) drive four of the seven components — 75% of the total weight
    # — so the weighted sum was mostly the same evidence counted repeatedly.
    # It also created step cliffs at 0.80 and 0.85: a visual score moving
    # 0.84 -> 0.85 moved the total 0.640 -> 0.872 on an otherwise unchanged
    # product. Both are removed. Visual similarity is now counted exactly once,
    # in the 35% visual component; attributes the product text cannot support
    # are excluded via the applicability flags and the weights renormalize.
    # `visual_verified` is still used, but only to decide how much to trust the
    # average-RGB colour valve above against a real image comparison.

    # 6. Price Match (5%) — only assessable when a target price is supplied.
    price_score = INAPPLICABLE_DISPLAY
    price_applicable = False
    if target_price and target_price > 0:
        price_applicable = True
        price_diff = abs(product.price - target_price)
        price_score = max(0.0, 1.0 - (price_diff / target_price))

    # 7. Availability (5%)
    avail_score = 1.0 if product.availability else 0.0

    # Calculate Total FARS Score with renormalization over ASSESSABLE
    # components only. Visual and availability are always assessable.
    components = [
        (W_VISUAL, visual_score, True),
        (W_COLOR, color_score, color_applicable),
        (W_FABRIC, fabric_score, fabric_applicable),
        (W_PATTERN, pattern_score, pattern_applicable),
        (W_FIT, fit_score, fit_applicable),
        (W_PRICE, price_score, price_applicable),
        (W_AVAILABILITY, avail_score, True),
    ]
    weight_sum = sum(w for w, _, applicable in components if applicable)
    if weight_sum > 0:
        total_score = sum(w * s for w, s, applicable in components if applicable) / weight_sum
    else:
        total_score = 0.0

    return FARSSubScores(
        visual=round(visual_score, 3),
        color=round(color_score, 3),
        fabric=round(fabric_score, 3),
        pattern=round(pattern_score, 3),
        fit=round(fit_score, 3),
        price=round(price_score, 3),
        availability=round(avail_score, 3),
        total=round(total_score, 3),
        color_assessable=color_applicable,
        fabric_assessable=fabric_applicable,
        pattern_assessable=pattern_applicable,
        fit_assessable=fit_applicable,
        price_assessable=price_applicable,
    )
