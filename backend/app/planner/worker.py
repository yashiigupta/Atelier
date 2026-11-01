import asyncio
import base64
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import List, Optional, Callable, Dict, Any, Tuple

import httpx
from app.schemas.fashion import ClothingItem, Product, ProductMatch, FARSSubScores
from app.tools.ranking.fars import (
    calculate_fars_score, category_matches, COLOR_SYNONYMS,
    split_color, base_color_family, clean_color, pattern_from_text, price_within,
    requested_color_families
)
from app.tools.ranking import embedding_ranker
from app.tools.search import fetch_engine
from app.tools.search.marketplace_tool import (
    AmazonScraper,
    MyntraScraper,
    FlipkartScraper,
    SavanaScraper,
    AjioScraper,
    MeeshoScraper
)
from app.tools.search.replay_store import get_replay_store, replay_mode
from app.core.config import get_openai_client, get_vlm_model
from app.core.decision_trace import DecisionTrace
from app.core.timing import SpanRecorder
from app.core.vlm_breaker import get_vlm_breaker, vlm_chat, vlm_ready
from app.tools.vision.verdict_cache import get_verdict_cache, request_key

from app.core.logging_config import get_logger

log = get_logger(__name__)

# How many top-ranked candidates get fine-grained multimodal verification.
# Raised from 4 -> 8: verification is the only signal that produces an
# authoritative visual score (raw calibrated embedding cosines top out ~0.71), so covering
# more of the head of the ranking lets a genuine match actually clear the
# confidence threshold instead of stalling in the 60s.
#
# This constant is the cascade's cost knob: recall is bought from the cheap
# embedding scan over the WHOLE pool, and only these K candidates reach the
# expensive verifier. The value that belongs here is wherever retention of the
# verifier's own top-5 plateaus — sweep it with FSA_VLM_VERIFY_CHUNK=1 and the
# verdict cache, which makes the sweep affordable and its result reproducible.
VLM_VERIFY_TOP_K = 8

# Verification prompt as a TEMPLATE, so the verdict cache can hash the exact
# text that was sent. Inlining it at the call site meant the prompt could change
# without anything downstream noticing — and cached verdicts produced under an
# older prompt would then be served as if they were current.
VERIFY_PROMPT_TEMPLATE = (
    "Image 0 is a cropped photo of a clothing item a shopper wants to buy "
    "(category: {category}, color: {color}).\n"
    "The next {n} {image_word}, numbered in order:\n"
    "{listing}\n\n"
    "For EACH product image, rate how visually similar the garment is to Image 0 "
    "on a 0.0-1.0 scale. Judge color hue, print/pattern, silhouette, neckline, sleeve "
    "style, fabric texture and overall construction. Be strict: 0.9+ means near-identical "
    "(could be the exact same product), 0.7 means same style with small differences, "
    "below 0.4 means clearly different.\n"
    'Return ONLY JSON: {{"scores": [s1, s2, ...]}} with exactly '
    "{n} numbers in product order."
)


def verify_chunk_size() -> int:
    """How many products go into one verification request.

    0 (default) = one batched request for all top-K, which is the production
    path: one round trip instead of K.

    1 = one product per request. Slower and K times the requests, but each
    verdict then depends on exactly one product, so the cache key covers a
    single item and every verdict becomes individually reusable. That is what
    makes a verify-top-K sweep possible under a 20-request/day quota.

    Read from the environment on every call rather than captured at import, so a
    script can set it without re-importing the module."""
    raw = (os.environ.get("FSA_VLM_VERIFY_CHUNK") or "0").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        log.warning(f"FSA_VLM_VERIFY_CHUNK={raw!r} is not an integer; "
                    f"using one batched request per round.")
        return 0

# Distinctive silhouette words sellers actually put in product titles
STYLE_FIT_TERMS = {"anarkali", "a-line", "flared", "fit and flare", "straight", "bodycon", "wide leg", "bootcut", "skinny"}

# --------------------------------------------------------------------------- #
# Ranking constants.
#
# These were bare literals scattered through the scoring path. That matters more
# here than in most code: FARS is presented to the user as a percentage match, so
# a reviewer who cannot trace where 0.55 or 0.85 came from has no reason to trust
# the number. Each one below says what it does and why it is set where it is.
# None of them is tuned against ground truth yet — they are reasoned defaults,
# and that is worth stating plainly rather than hiding behind a literal.
# --------------------------------------------------------------------------- #

# Ceilings on the TEXT-ONLY visual estimate, used when a real image comparison
# was impossible. They exist to enforce an ordering invariant: a listing we never
# saw must never outrank one we did. Both sit below the ~0.71 that a genuine
# mid-range embedding cosine produces.
VISUAL_CAP_NO_IMAGE = 0.55      # no product photo at all
VISUAL_CAP_UNSCORED = 0.65      # photo exists but the embedding model was unavailable

# An embedding cosine this high is treated as a real visual confirmation, on par
# with a VLM judgment, for the purposes of trusting it over the noisy average-RGB
# colour valve. Set high because calibrated cosines rarely reach it except for
# near-identical garments.
VISUAL_VERIFIED_MIN = 0.85

# Weights for the text-only visual fallback (must sum to 1.0). Colour dominates
# because it is the attribute sellers state most reliably in a title.
TEXT_FALLBACK_W_COLOR = 0.50
TEXT_FALLBACK_W_FABRIC = 0.25
TEXT_FALLBACK_W_PATTERN = 0.25
# Partial-credit levels for a colour hit in the product text.
TEXT_FALLBACK_BASE_FAMILY = 0.90   # base family named ("blue" for "indigo blue")
TEXT_FALLBACK_SYNONYM = 0.70       # a family synonym ("navy" for "blue")
TEXT_FALLBACK_NEUTRAL = 0.50       # attribute not stated -> neither credit nor penalty

# Sub-score thresholds used when WORDING the explanation (not when ranking).
# Deliberately separate from the ranking constants so tuning prose can never
# change results.
EXPLAIN_COLOR_OK_MIN = 0.80        # confident enough to claim "same colour"
EXPLAIN_STRENGTH_MIN = 0.70        # confident enough to list as a strength

# Colour-aware final pick: if the top-FARS result's colour is clearly off, prefer
# a colour-matching candidate within this much FARS of it. Shoppers treat a wrong
# colour as a wrong result even when everything else matches, so a small ranking
# sacrifice for a correct colour is worth it — but only a small one.
COLOR_PREFERENCE_MIN = 0.70        # what counts as "colour matches"
COLOR_PREFERENCE_FARS_TOLERANCE = 0.12

# "Budget pick" selection: how far below the best match a cheaper option may
# score and still be offered as a genuine alternative rather than a downgrade.
BUDGET_PICK_MAX_FARS_DROP = 0.22

# A response smaller than this is an error page, tracking pixel or placeholder,
# not a product photo.
MIN_IMAGE_BYTES = 500

# How much ranking quality we will trade to show a listing the shopper can
# actually see and buy. A blank tile with no price reads as broken software, so a
# usable result a few points lower is the better outcome — but only a few points:
# beyond this we show the best match and let the UI mark it incomplete.
PRESENTABLE_FARS_TOLERANCE = 0.15

# Placeholder visual score for the pre-scoring pass that applies the gender gate
# before any image is fetched. The value is irrelevant to the outcome — the pass
# only checks whether FARS collapses to 0 (a gender contradiction) — but it must
# be non-zero or every candidate would be dropped.
GATE_PRESCORE_VISUAL = 0.70

# The marketplaces searched, as the single source of truth. Hoisted out of
# RetrievalWorker.__init__ so the count can be READ without constructing a
# worker: the UI hard-coded "6 Indian marketplaces" in three places and the
# benchmark doc listed five, none of them derived from this registry. /api/meta
# now serves these names and the frontend fills its copy from them.
#
# Ajio and Meesho are included because the fetch engine escalates to a headless
# browser / DuckDuckGo image-enrichment fallback when their bot walls block the
# HTTP client, so they contribute real image-bearing candidates rather than noise.
# They are also the first to go quiet when Playwright is missing.
MARKETPLACE_SCRAPERS = {
    "Amazon": AmazonScraper,
    "Myntra": MyntraScraper,
    "Flipkart": FlipkartScraper,
    "Ajio": AjioScraper,
    "Meesho": MeeshoScraper,
    "Savana": SavanaScraper,
}

MARKETPLACE_NAMES = tuple(MARKETPLACE_SCRAPERS)


def build_scrapers():
    """Fresh scraper instances for one worker (they hold per-search state)."""
    return {name: cls() for name, cls in MARKETPLACE_SCRAPERS.items()}


@dataclass
class RoundOutcome:
    """What one retrieval round did — and, crucially, WHY it fell short.

    This is the observation an agent reasons over. The counts are not logging
    decoration: each one distinguishes a different failure mode that calls for a
    different next action.

      dropped_category high  -> the query is pulling the wrong product type;
                                the category word is being misread by the seller
                                side. Rephrase the noun.
      dropped_gender high    -> the query is missing a gender qualifier.
      raw_candidates ~0      -> the marketplace matched nothing at all; the query
                                is over-specific (a rare colour modifier acting
                                as a hard filter) or the scraper was blocked.
      dropped_duplicate high -> this query returned what a previous one already
                                did; it added no new information.
      best colour sub-score 0 -> the right SHAPE is being found in the wrong
                                colour. Broaden or restate the colour.
      best visual low         -> nothing that looks like the query image is
                                being surfaced; text search is the bottleneck,
                                so try image-first retrieval.
    """
    query: str
    marketplaces: List[str] = field(default_factory=list)
    raw_candidates: int = 0
    index_candidates: int = 0
    dropped_category: int = 0
    dropped_price: int = 0
    dropped_duplicate: int = 0
    dropped_gender: int = 0
    scored: int = 0
    vlm_verified: int = 0
    best_this_round: Optional[ProductMatch] = None
    sample_titles: List[str] = field(default_factory=list)
    cancelled: bool = False

    def as_observation(self, best_overall: Optional[ProductMatch]) -> Dict[str, Any]:
        """Compact, model-readable summary. Kept small on purpose — a long
        observation buries the signal and costs tokens on every step."""
        obs: Dict[str, Any] = {
            "query": self.query,
            "marketplaces_searched": self.marketplaces,
            "candidates_returned": self.raw_candidates,
            "new_after_dedupe": self.scored,
            "dropped": {
                "wrong_category": self.dropped_category,
                "wrong_gender": self.dropped_gender,
                "already_seen": self.dropped_duplicate,
                "over_budget": self.dropped_price,
            },
        }
        if self.index_candidates:
            obs["from_own_image_index"] = self.index_candidates
        if best_overall:
            s = best_overall.sub_scores
            obs["best_so_far"] = {
                "score_pct": int(best_overall.fars_score * 100),
                "title": best_overall.product.title[:80],
                "marketplace": best_overall.product.marketplace,
                # The per-attribute breakdown IS the diagnosis.
                "sub_scores": {"visual": s.visual, "colour": s.color,
                               "pattern": s.pattern, "fit": s.fit},
            }
        else:
            obs["best_so_far"] = None
        if self.sample_titles:
            obs["top_titles_this_round"] = self.sample_titles
        return obs


class RetrievalWorker:
    """Retrieval and ranking for ONE garment (retrieval-first, Lens-style).

    Round N: search ALL marketplaces in parallel with query variant N
      -> pool + dedupe candidates, hard category & gender gates
      -> embed the query crop and EVERY candidate photo with the local embedding
         model and rank by visual similarity (<1s, so no candidate is eliminated
         by weak title text before being SEEN)
      -> fine-grained VLM verification of the top few only
      -> best FARS >= threshold? stop. Otherwise next query variant.

    NOTE ON WHAT THIS IS: a bounded retry loop over a statically-built list of
    query formulations, with a scalar early-stop. It is not an agent — nothing
    here chooses WHAT to do next, only WHETHER to continue. Every scraper runs
    every round regardless of prior results, the query ladder is fixed at
    construction by build_query_variants(), and the two VLM calls are pure
    transformations (image -> attributes, image pair -> similarity score) with no
    tool schema and no control flow driven by model output. The genuinely
    non-trivial parts are the cheap-then-expensive two-stage rank and the
    progressive query broadening; describing it as agentic obscures both.
    """

    def __init__(
        self,
        item_id: int,
        query_item: ClothingItem,
        crop_bytes: Optional[bytes],
        confidence_threshold: float = 0.90,
        event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        price_constraint: Optional[dict] = None,
        results_per_item: int = 3,
        search_strategy: str = "ladder",
        is_cancelled: Optional[Callable[[], bool]] = None,
        retrieval_budget_s: Optional[float] = None,
        spans: Optional[SpanRecorder] = None,
    ):
        # Polled between rounds and between agent steps. Cancellation used to be
        # checked ONCE before execute() and never again, so a closed browser tab
        # left an agent making billable LLM calls and scraper requests to
        # completion — a regression against the disconnect handling it was
        # supposed to benefit from.
        self._is_cancelled = is_cancelled
        # Wall-clock this worker may spend on RETRIEVAL, derived by the planner
        # from the remaining whole-search deadline. The agent's own cap used to be
        # a fixed 100s under a 120s total, so a multi-garment agent search was
        # nearly always truncated by the outer deadline — and a truncated agent
        # run is worse than a completed ladder run.
        self.retrieval_budget_s = retrieval_budget_s
        # "ladder" = deterministic query ladder (baseline).
        # "agent"  = model-driven tool-calling policy, with ladder fallback.
        self.search_strategy = (search_strategy or "ladder").lower()
        self.item_id = item_id
        self.query_item = query_item
        self.crop_bytes = crop_bytes
        self.confidence_threshold = confidence_threshold
        self.event_callback = event_callback
        # Optional budget parsed from the shopper's hint (e.g. "below ₹500").
        self.price_constraint = price_constraint
        # How many varied options to return per item (best / budget / design…).
        self.results_per_item = max(1, min(5, results_per_item))
        self.top_results: List[ProductMatch] = []

        # Understand design words in the colour description. If the shopper wrote
        # "rust orange with white embroidery" or "off white with dark blue
        # patterns", derive the pattern (Embroidered / Printed) so we can search
        # and score for it — the colour itself is handled by _primary_color().
        if not (self.query_item.pattern or "").strip():
            derived = pattern_from_text(self.query_item.color or "")
            if derived:
                self.query_item.pattern = derived

        # All fully-scored candidates across rounds, sorted by FARS desc after
        # execute(). Used for Top-K benchmark metrics and alternates.
        self.ranked_matches: List[ProductMatch] = []

        # Cross-round accumulators. Promoted from execute()'s locals to instance
        # state so BOTH search strategies — the fixed ladder and the tool-calling
        # agent — accumulate into the same pool through run_round().
        self._seen_urls: set = set()
        self._scored_by_url: Dict[str, ProductMatch] = {}
        # Searches already performed, so the ladder fallback does not repeat what
        # the agent already tried. _seen_urls dedupes RESULTS; this dedupes the
        # scraper calls themselves, which are the expensive part.
        self._searched: set = set()
        self.best_overall: Optional[ProductMatch] = None
        # Set by whichever strategy ran, for provenance and the A/B.
        self.strategy: str = "ladder"
        self.agent_trace: List[Dict[str, Any]] = []

        # Where the wall-clock went. Shared by the planner across all garments so
        # the numbers describe the whole search (see core/timing.py for why stage
        # times are occupancy rather than additive cost); a worker constructed on
        # its own — the benchmark, tests — gets a private recorder.
        self.spans = spans or SpanRecorder()

        # Verification cost accounting, reported per query by the benchmark.
        # `api_calls` is the number that maps to quota and to money; the hit rate
        # is what makes an evaluation sweep affordable.
        self.verify_cache_hits = 0
        self.verify_cache_misses = 0
        self.verify_api_calls = 0
        # Candidates whose verification was skipped because the provider had
        # already refused for quota. Reported separately so a low verification
        # count reads as "we declined to call" rather than "the cache covered it".
        self.verify_skipped_breaker = 0

        # Replay mode (see tools/search/replay_store.py): searches that had no
        # recording and so returned nothing. Non-zero means the recording is
        # incomplete and this run's numbers are not comparable.
        self.replay_misses = 0
        # One JSONL file of every search decision this worker makes.
        self.decision_trace = DecisionTrace(item_id)

        self._image_cache: Dict[str, Optional[bytes]] = {}
        # Cap concurrent image downloads — the deeper candidate pool means
        # ~120 product photos per search; unbounded gather would open too many
        # sockets at once.
        self._download_sem = asyncio.Semaphore(24)

        # Image-download headers come from fetch_engine so the User-Agent has a
        # single definition (it was copy-pasted into four files).
        self.headers = fetch_engine.image_headers()

        self.scrapers = build_scrapers()

    def cancelled(self) -> bool:
        """True once the client has gone away. Never raises — a broken callback
        must not be able to take a search down."""
        try:
            return bool(self._is_cancelled and self._is_cancelled())
        except Exception:
            return False

    def log(self, message: str, marketplace: Optional[str] = None,
            best_score: Optional[float] = None, best_match: Optional[Product] = None,
            agent_step: Optional[Dict[str, Any]] = None, stage: Optional[str] = None):
        """Push a progress event to the client.

        `agent_step` carries the agent's decision as STRUCTURED data (action,
        query, rationale, what came back) rather than only as prose inside
        `message`. The UI renders it as a reasoning timeline — without this the
        agent is invisible to a user, who would see the same result cards as the
        deterministic ladder and have no way to tell a policy decision was made.

        `stage` ("search", "rank" or "verify") tells the UI's step tracker which
        part of a retrieval round has started. Sent only when given."""
        if self.event_callback:
            payload = {
                "worker_id": self.item_id,
                "category": self.query_item.category,
                "marketplace": marketplace,
                "message": message,
                "best_score": best_score,
                "best_match": best_match.model_dump() if best_match else None,
                "agent_step": agent_step,
            }
            if stage:
                payload["stage"] = stage
            self.event_callback(payload)

    # ------------------------------------------------------------------ #
    # Query construction
    # ------------------------------------------------------------------ #

    def _category_phrase(self) -> str:
        cat = self.query_item.category.lower().strip()
        if "kurta set" in cat or "kurti set" in cat:
            return "kurta set with dupatta"
        if "co-ord" in cat or "coord" in cat:
            return "co-ord set"
        return self.query_item.category

    def _seller_title_phrase(self) -> Optional[str]:
        """A query worded the way sellers actually title coordinated Indian
        sets on marketplaces (e.g. 'anarkali kurta pant dupatta set'), so the
        exact listing surfaces in text search. None for non-set categories."""
        cat = self.query_item.category.lower().strip()
        if "kurta set" in cat or "kurti set" in cat or "anarkali" in cat:
            style = ""
            if self.query_item.fit and "anarkali" in self.query_item.fit.lower():
                style = "anarkali"
            return " ".join(p for p in [style, "kurta pant dupatta set"] if p)
        if "co-ord" in cat or "coord" in cat:
            return "top and bottom co-ord set"
        return None

    def _primary_color(self) -> str:
        """The dominant colour the shopper meant — the part before 'with/and/,',
        with design words stripped. 'black with red indian design' -> 'black';
        'off white with dark blue patterns' -> 'off white'."""
        primary, _ = split_color(self.query_item.color or "")
        primary = primary or (self.query_item.color or "")
        return (clean_color(primary) or primary).strip()

    def _base_color(self) -> str:
        """Reduces the PRIMARY colour to its search-friendly base family.
        Marketplace search engines treat rare modifiers as hard filters, so
        'Indigo Blue' excludes listings titled just 'blue'. We broaden to the
        base family ('blue') in later query rounds to recover them."""
        return base_color_family(self._primary_color())

    def _search_color(self) -> str:
        """Colour string for the query. For a two-tone request ('brown with
        white shoes') include BOTH colours so two-tone products surface;
        otherwise the primary colour with its modifier."""
        fams = requested_color_families(self.query_item.color or "")
        if len(fams) >= 2:
            return " and ".join(fams)  # natural phrasing ('brown and white') matches marketplace search
        return self._primary_color()

    def _query_text(self) -> str:
        """Natural-language description of the item for text->image ranking,
        e.g. 'men white japanese text t-shirt', 'brown and white shoes'."""
        it = self.query_item
        gender = it.gender if it.gender and it.gender.lower() != "unisex" else ""
        color = self._search_color()
        detail = (it.keywords or "").strip()
        if not detail and it.pattern and it.pattern.lower() != "solid":
            detail = it.pattern
        parts = [gender, color, detail, it.fabric or "", self._category_phrase()]
        return " ".join(str(p) for p in parts if p).strip()

    def build_query_variants(self) -> List[str]:
        """Ordered query formulations, broadening progressively. The two big
        recall killers are (a) seller wording disagreeing with our attributes
        (Printed vs Embroidered) and (b) an over-specific color term the vision
        model emitted ('Indigo Blue') that the marketplace treats as a hard
        filter. So later rounds drop attributes AND reduce color to its base
        family. Candidates from every round are pooled and visually ranked, so
        a product surfaced only by the broad query still competes."""
        item = self.query_item
        gender = item.gender if item.gender and item.gender.lower() != "unisex" else None
        style = item.fit if item.fit and item.fit.lower().strip() in STYLE_FIT_TERMS else None
        pattern = item.pattern if item.pattern and item.pattern.lower() not in ("solid",) else None
        base_color = self._base_color()
        # Colour token for queries. Two-tone requests include both colours;
        # single-colour requests use the primary (a compound accent phrase like
        # "black with red design" is reduced to just "black").
        color = self._search_color()

        def make(*parts):
            return " ".join(str(p) for p in parts if p)

        seller_phrase = self._seller_title_phrase()
        fams = requested_color_families(self.query_item.color or "")
        # Distinctive keywords the shopper used ('japanese text', 'anime'…) that
        # marketplace search understands directly — search them verbatim.
        keywords = (self.query_item.keywords or "").strip() or None
        keyword_variant = make(gender, color, keywords, self._category_phrase()) if keywords else None
        # Fashion vocabulary that actually surfaces multi-colour items on
        # marketplaces ('brown white shoes' returns brown shoes; 'colourblock'
        # / 'two tone' returns genuinely two-tone products).
        two_tone_variant = make(gender, color, "colourblock", self._category_phrase()) if len(fams) >= 2 else None
        two_tone_variant2 = make(gender, color, "two tone", self._category_phrase()) if len(fams) >= 2 else None
        # For graphic prints, "graphic printed" surfaces slogan/character tees.
        graphic_variant = make(gender, color, "graphic printed", self._category_phrase()) if (pattern and "print" in pattern.lower()) else None

        variants = [
            # 0. Shopper's own words — colour + distinctive keywords (e.g.
            #    'men white japanese text t-shirt'). Marketplaces' search
            #    understands these directly, so this is the strongest recall.
            keyword_variant,
            # 1. Fully detailed (best precision when seller wording agrees)
            make(gender, color, item.fabric, pattern, style, self._category_phrase()),
            # 2. Seller-title convention — worded like the actual listing title.
            make(gender, color, seller_phrase) if seller_phrase else None,
            # 2b. Multi-colour / graphic recall boosters.
            two_tone_variant, two_tone_variant2, graphic_variant,
            # 3. Drop fabric+pattern (often mismatched), keep silhouette + full color
            make(gender, color, style, self._category_phrase()),
            # 4. Base-color broad — recovers listings the specific color excluded
            make(gender, base_color, self._category_phrase()),
            # 5. Minimal base-color net (widest recall)
            make(base_color, self._category_phrase()),
        ]
        # Dedupe while preserving order (skip None / empty variants)
        seen, unique = set(), []
        for v in variants:
            if not v:
                continue
            v = v.strip()
            if v and v not in seen:
                seen.add(v)
                unique.append(v)
        return unique

    # ------------------------------------------------------------------ #
    # Candidate gathering
    # ------------------------------------------------------------------ #

    async def gather_index_candidates(self) -> List[Product]:
        """Image-first candidates from our own visual catalog index (if built).
        Returns [] when no index exists or there is no crop — pipeline then
        behaves exactly as text-only."""
        if not self.crop_bytes:
            log.debug("Visual index skipped: no query crop (text-only search).")
            return []
        try:
            from app.tools.search.visual.index_source import get_default_source
            source = get_default_source()
            if source is None:
                # Say so explicitly. This is the normal state — no index has ever
                # been built at data/catalog_index — and it used to return an
                # empty list in silence while the UI advertised the feature, so
                # a headline capability could be entirely absent with no signal
                # anywhere. Debug level because it fires once per garment.
                log.debug("Visual index unavailable (not built) — retrieval is "
                          "text-query-driven with visual re-ranking only. Build it "
                          "with: python backend/scripts/build_index.py --append")
                return []
            with self.spans.span("index"):
                products = await source.search_by_image(self.crop_bytes, self.query_item, limit=40)
            if products:
                self.log(f"Visual index: {len(products)} image-matched candidates from own catalog.",
                         marketplace="Index")
            else:
                log.info("Visual index is built but returned no candidates for this crop.")
            return products
        except Exception as e:
            log.warning(f"Visual index retrieval failed, continuing without it: {e}")
            return []

    @staticmethod
    def _search_key(query: str, marketplaces: Optional[List[str]] = None) -> tuple:
        """Identity of a search: the normalized query plus the site subset."""
        return (" ".join((query or "").lower().split()),
                tuple(sorted(marketplaces)) if marketplaces else None)

    def already_searched(self, query: str,
                         marketplaces: Optional[List[str]] = None) -> bool:
        return self._search_key(query, marketplaces) in self._searched

    async def gather_candidates(self, query: str,
                                marketplaces: Optional[List[str]] = None) -> List[Product]:
        """Searches marketplaces in parallel and pools the results.

        `marketplaces` restricts the search to a subset. The ladder always passes
        None (search everything, every round); the agent can target specific
        sites — which is one of the things it can do that the ladder cannot, e.g.
        going back to only the marketplace that produced the best hit so far, or
        skipping ones that returned nothing."""
        names = [n for n in (marketplaces or self.scrapers.keys()) if n in self.scrapers]
        if not names:
            names = list(self.scrapers.keys())
        # Every retrieval round (ladder or agent) starts here.
        self.log(f"Searching {', '.join(names)} for '{query}'...", stage="search")

        mode = replay_mode()
        store = get_replay_store()

        async def run(name: str) -> List[Product]:
            try:
                if mode != "off":
                    cached = store.get_products(name, query)
                    # A stored EMPTY result is re-scraped in record mode: the
                    # scrapers return [] when blocked, so it may be a failure.
                    if cached or (cached is not None and mode == "replay"):
                        return cached
                    if mode == "replay":
                        # Never go live in replay mode: count the gap instead.
                        self.replay_misses += 1
                        return []
                result = await self.scrapers[name].search(query, self.query_item.category, self.query_item.color)
                if mode == "record":
                    # Empty results are recorded too (replay serves them as
                    # []). A search that RAISED is not recorded.
                    store.put_products(name, query, result)
                return result
            except Exception as e:
                log.warning(f"{name} search failed: {e}")
                return []

        # One span around the whole fan-out, not one per marketplace: the
        # scrapers run concurrently, so per-scraper times would sum to several
        # times the wall-clock they actually consumed.
        with self.spans.span("scrape", items=len(names)):
            results = await asyncio.gather(*(run(n) for n in names))
        pooled: List[Product] = []
        for name, products in zip(names, results):
            self.log(f"{name}: {len(products)} candidates", marketplace=name)
            pooled.extend(products)
        return pooled

    def apply_gates(self, candidates: List[Product]) -> List[Product]:
        """Hard category gate — a sneaker can never rank for a jeans query."""
        kept = [
            p for p in candidates
            if category_matches(self.query_item.category, f"{p.title} {p.url}")
        ]
        dropped = len(candidates) - len(kept)
        if dropped:
            self.log(f"Category gate dropped {dropped} off-category candidates.")
        return kept

    def apply_price_gate(self, candidates: List[Product]) -> List[Product]:
        """Hard budget filter. Drops candidates whose KNOWN price violates the
        constraint; keeps unknown-price (0) items since we can't judge them."""
        pc = self.price_constraint
        if not pc:
            return candidates
        kept = [p for p in candidates if price_within(p.price or 0, pc)]
        dropped = len(candidates) - len(kept)
        if dropped:
            self.log(f"Price filter dropped {dropped} out-of-budget candidates.")
        return kept

    async def fetch_image_bytes(self, url: str) -> Optional[bytes]:
        if url in self._image_cache:
            return self._image_cache[url]
        mode = replay_mode()
        store = get_replay_store()
        content = store.get_image(url) if mode != "off" and url else None
        if content is None and mode != "replay":
            try:
                if url and url.startswith("http"):
                    async with self._download_sem:
                        async with httpx.AsyncClient(headers=self.headers, timeout=8, follow_redirects=True) as client:
                            response = await client.get(url)
                            if response.status_code == 200 and len(response.content) > MIN_IMAGE_BYTES:
                                content = response.content
            except Exception as e:
                log.debug(f"Failed to download image {url}: {e}")
            if content and mode == "record":
                store.put_image(url, content)
        self._image_cache[url] = content
        return content

    # ------------------------------------------------------------------ #
    # Visual scoring
    # ------------------------------------------------------------------ #

    def text_visual_fallback(self, product: Product) -> float:
        """Cheap text-only visual estimate used when no images are available."""
        color_match = 0.0
        q_color = self._primary_color().lower().strip()
        p_text = f"{product.brand.lower()} {product.title.lower()}"
        if q_color in p_text:
            color_match = 1.0
        else:
            base_color = base_color_family(q_color)
            if base_color in p_text:
                color_match = TEXT_FALLBACK_BASE_FAMILY
            else:
                for syn in COLOR_SYNONYMS.get(base_color, []):
                    if syn in p_text:
                        color_match = TEXT_FALLBACK_SYNONYM
                        break

        fabric_match = TEXT_FALLBACK_NEUTRAL
        if self.query_item.fabric and self.query_item.fabric.lower().strip() in p_text:
            fabric_match = 1.0

        pattern_match = TEXT_FALLBACK_NEUTRAL
        if self.query_item.pattern and self.query_item.pattern.lower().strip() in p_text:
            pattern_match = 1.0

        return (TEXT_FALLBACK_W_COLOR * color_match
                + TEXT_FALLBACK_W_FABRIC * fabric_match
                + TEXT_FALLBACK_W_PATTERN * pattern_match)

    async def embedding_rank(self, candidates: List[Product]) -> List[Tuple[Product, float, Optional[bytes], bool]]:
        """Downloads all candidate images concurrently and scores EVERY one
        against the query crop with FashionCLIP.
        Returns (product, visual_score, image_bytes, embedding_scored)."""
        # Downloads and scoring are timed separately: they are the two halves of
        # the cheap stage and they have completely different fixes — one is
        # network-bound and one is GPU/CPU-bound.
        with self.spans.span("image_fetch", items=len(candidates)):
            images = await asyncio.gather(*(self.fetch_image_bytes(p.image_url) for p in candidates))

        clip_scores: List[Optional[float]] = [None] * len(candidates)
        if embedding_ranker.is_available():
            with self.spans.span("embed", items=len(candidates)):
                if self.crop_bytes:
                    # Image search: compare the query crop to each product photo.
                    clip_scores = await embedding_ranker.score_candidates(self.crop_bytes, list(images))
                else:
                    # Text-only search: rank product photos by how well they match
                    # the natural-language request (text->image semantic search).
                    clip_scores = await embedding_ranker.score_candidates_by_text(self._query_text(), list(images))

        results = []
        for p, img, clip in zip(candidates, images, clip_scores):
            if clip is not None:
                results.append((p, clip, img, True))
            else:
                # No image or no embedding model — capped text estimate so
                # unseen listings can never outrank visually-scored ones.
                cap = VISUAL_CAP_NO_IMAGE if img is None else VISUAL_CAP_UNSCORED
                results.append((p, min(self.text_visual_fallback(p), cap), img, False))
        results.sort(key=lambda r: r[1], reverse=True)
        return results

    def _verify_prompt(self, group: List[Tuple[Product, Optional[bytes]]]) -> str:
        """The exact text sent for this group. Also the cache key material, so it
        must be a pure function of the group and the query."""
        n = len(group)
        return VERIFY_PROMPT_TEMPLATE.format(
            category=self.query_item.category,
            color=self.query_item.color,
            n=n,
            image_word=("image is a marketplace product photo" if n == 1
                        else "images are marketplace product photos"),
            listing="\n".join(
                f"Product {i+1}: {p.brand} - {p.title[:90]}"
                for i, (p, _) in enumerate(group)
            ),
        )

    async def _verify_call(
        self, prompt: str, group: List[Tuple[Product, Optional[bytes]]]
    ) -> Dict[str, float]:
        """One verification request. Returns {} on any failure — a missing
        verdict degrades to the raw embedding score, which is the whole point of
        having a cheap first stage."""
        client = get_openai_client()
        try:
            crop_b64 = base64.b64encode(self.crop_bytes).decode("utf-8")
            content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{crop_b64}"}})
            for _, img in group:
                b64 = base64.b64encode(img).decode("utf-8")
                content.append({"type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

            # Counted here — immediately before the request and inside the same
            # try — so `verify_api_calls` and the verify span's `calls` always
            # agree. Incrementing it in the caller instead let the two disagree
            # whenever request construction failed: one number said a call was
            # made, the other said none was, and both claimed to count API calls.
            # A request that fails AFTER being sent still counts: it spent quota.
            self.verify_api_calls += 1
            with self.spans.span("verify", items=len(group)):
                response = await vlm_chat(
                    client,
                    model=get_vlm_model(),
                    messages=[{"role": "user", "content": content}],
                    response_format={"type": "json_object"},
                    timeout=30
                )
            data = json.loads(response.choices[0].message.content)
            raw_scores = data.get("scores", [])
            verified = {}
            for n, (p, _) in enumerate(group):
                if n < len(raw_scores):
                    verified[p.url] = min(1.0, max(0.0, float(raw_scores[n])))
            return verified
        except Exception as e:
            log.warning(f"VLM verification failed ({get_vlm_model()}): {e}. "
                        f"Falling back to raw embedding scores for these "
                        f"{len(group)} candidate(s).")
            return {}

    async def vlm_verify(
        self, top: List[Tuple[Product, float, Optional[bytes], bool]]
    ) -> Dict[str, float]:
        """Fine-grained multimodal verification of the top candidates.

        Returns {product_url: verified_visual_score}. Verdicts are read from and
        written to the durable cache (see tools/vision/verdict_cache.py), keyed
        by a hash of the complete model input, so a repeated evaluation costs no
        API calls and produces identical numbers."""
        client = get_openai_client()

        # Dedupe by URL: two identical listings in one group would collide on the
        # cache key's url field and the second would silently overwrite the first.
        verifiable: List[Tuple[Product, Optional[bytes]]] = []
        seen: set = set()
        for p, _, img, _ in top:
            if img and p.url not in seen:
                seen.add(p.url)
                verifiable.append((p, img))

        if not client or not self.crop_bytes or not verifiable:
            return {}

        chunk = verify_chunk_size()
        groups = ([verifiable] if chunk <= 0
                  else [verifiable[i:i + chunk] for i in range(0, len(verifiable), chunk)])

        cache = get_verdict_cache()
        crop_sha = hashlib.sha256(self.crop_bytes).hexdigest()[:16]
        verified: Dict[str, float] = {}
        # Per-invocation, not cumulative: logging the running totals every round
        # made the second round claim to have served every verdict of the first.
        hits_here = calls_here = skipped_here = 0

        for group in groups:
            prompt = self._verify_prompt(group)
            images = [img for _, img in group]
            key = request_key(model=get_vlm_model(), prompt=prompt,
                              crop_bytes=self.crop_bytes, image_bytes=images)

            cached = cache.get(key, [p.url for p, _ in group])
            if cached is not None:
                self.verify_cache_hits += len(cached)
                hits_here += len(cached)
                verified.update(cached)
                continue

            # Counted before the breaker check: the cache genuinely could not
            # serve this group, whatever we decide to do next. Keeping the two
            # facts separate is what lets the report distinguish "the cache is
            # cold" from "we chose not to call".
            self.verify_cache_misses += len(group)

            # Quota already exhausted: skip rather than spend seconds being told
            # no. These candidates keep their raw embedding score, which is the
            # cheap stage doing exactly what it is there for. Checked per group
            # rather than once up front so a cooldown that expires mid-round is
            # picked up immediately.
            if not vlm_ready():
                self.verify_skipped_breaker += len(group)
                skipped_here += len(group)
                continue

            before = self.verify_api_calls
            scores = await self._verify_call(prompt, group)
            calls_here += self.verify_api_calls - before
            if scores:
                verified.update(scores)
                cache.put(key, scores, meta={
                    "model": get_vlm_model(),
                    "crop": crop_sha,
                    "group_size": len(group),
                    "prompt_sha": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16],
                    "query": f"{self.query_item.color} {self.query_item.category}".strip(),
                })

        if hits_here:
            log.info(f"VerdictCache: served {hits_here} verdict(s) from cache; "
                     f"{calls_here} API call(s) made this round.")
        if skipped_here:
            breaker = get_vlm_breaker()
            self.log(
                f"Skipped detailed verification of {skipped_here} candidate(s) — "
                f"the vision model is rate-limited for another "
                f"{int(breaker.remaining_s())}s. Ranking by image similarity only.",
                stage="verify",
            )
        return verified

    # ------------------------------------------------------------------ #
    # Explanation
    # ------------------------------------------------------------------ #

    def _color_honesty(self, match: ProductMatch):
        """Returns (color_ok, accent_missing, note) describing how well the
        colour actually matches, so we never overstate it."""
        s = match.sub_scores
        p_text = f"{match.product.brand} {match.product.title}".lower()
        primary = (self._primary_color() or self.query_item.color or "").strip()
        _, secondary = split_color(self.query_item.color or "")
        color_ok = s.color >= EXPLAIN_COLOR_OK_MIN
        # Accent/design colour the shopper mentioned (e.g. "dark blue" in
        # "off white with dark blue patterns") that the product doesn't state.
        accent_missing = False
        if secondary:
            accent_base = base_color_family(clean_color(secondary))
            if accent_base and accent_base not in p_text and clean_color(secondary) not in p_text:
                accent_missing = True
        return color_ok, accent_missing, primary

    def _honest_fallback(self, match: ProductMatch) -> str:
        product = match.product
        s = match.sub_scores
        color_ok, accent_missing, primary = self._color_honesty(match)
        cat = self.query_item.category
        strengths = []
        if s.pattern >= EXPLAIN_STRENGTH_MIN and self.query_item.pattern:
            strengths.append(f"{self.query_item.pattern.lower()} design")
        if s.visual >= EXPLAIN_STRENGTH_MIN:
            strengths.append("overall look")
        if s.fabric >= EXPLAIN_STRENGTH_MIN and self.query_item.fabric:
            strengths.append(f"{self.query_item.fabric.lower()} fabric")
        strengths_txt = ", ".join(strengths) if strengths else "silhouette and style"

        if color_ok and not accent_missing:
            lead = f"Great match for your {primary} {cat} — same colour, plus {strengths_txt}."
        elif color_ok and accent_missing:
            lead = (f"Matches your {primary} {cat} in the base colour and {strengths_txt}, "
                    f"but the accent/design colour may differ from your reference.")
        else:
            lead = (f"Not available in your exact {primary} shade — but this is a close match on "
                    f"{strengths_txt}, so it works if you're flexible on colour.")
        return f"{lead} ({int(s.total*100)}% overall match.)"

    async def generate_explanation(self, match: ProductMatch, runner_up: Optional[ProductMatch] = None) -> str:
        product = match.product
        sub_scores = match.sub_scores
        client = get_openai_client()
        # The deterministic fallback is already honest and already derived from the
        # real sub-scores, so a rate-limited provider costs polish and nothing
        # else. Checked before the prompt is built rather than after the request
        # fails, which is the whole point of the breaker.
        if not client or not vlm_ready():
            return self._honest_fallback(match)

        try:
            color_ok, accent_missing, primary = self._color_honesty(match)
            honesty = (
                f"COLOUR CHECK: the shopper asked for '{self.query_item.color}'. "
                + ("The product IS in that colour family. "
                   if color_ok else
                   "The product is NOT in that exact colour — do NOT claim a colour match; state plainly it isn't "
                   "available in that colour and pivot to what DOES match (print, silhouette, fabric). ")
                + ("Also, the specific accent/design colour the shopper mentioned may be absent — flag this gently. "
                   if accent_missing else "")
            )
            runner_up_text = ""
            if runner_up:
                runner_up_text = (
                    f"\nThe runner-up was '{runner_up.product.brand} {runner_up.product.title}' "
                    f"({runner_up.product.marketplace}, ₹{runner_up.product.price}, FARS {int(runner_up.fars_score*100)}%)."
                )

            prompt = (
                "You are an expert fashion advisor. Explain to the shopper WHY this product was picked as the closest "
                "purchasable match for the item in their photo — and be scrupulously honest about what differs. "
                "NEVER claim the colour matches if it doesn't.\n\n"
                f"Query Item: {self.query_item.gender or ''} {self.query_item.color} {self.query_item.category} "
                f"(fabric: {self.query_item.fabric or 'unknown'}, pattern: {self.query_item.pattern or 'unknown'}, "
                f"fit: {self.query_item.fit or 'unknown'}, sleeve: {self.query_item.sleeve or 'unknown'}, "
                f"neckline: {self.query_item.neckline or 'unknown'})\n\n"
                f"Chosen Product: '{product.brand} {product.title}' on {product.marketplace} at ₹{product.price}\n"
                f"{honesty}\n"
                f"{runner_up_text}\n\n"
                "Write 2-3 short, warm sentences: (1) if the colour matches, say so and name the strongest matches "
                "(print, silhouette, fabric); if the colour does NOT match, lead with 'Not available in your exact "
                "<colour>, but…' and sell the design/pattern/silhouette match instead; (2) any visible difference to "
                "know before buying. No markdown, plain text, no percentages."
            )

            response = await vlm_chat(
                client,
                model=get_vlm_model(),
                messages=[{"role": "user", "content": prompt}],
                timeout=12
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            log.warning(f"Explanation generation failed, using honest fallback: {e}")
            return self._honest_fallback(match)

    # ------------------------------------------------------------------ #
    # Main retrieval loop (bounded query-variant ladder with early stop)
    # ------------------------------------------------------------------ #

    def _select_color_aware(self, ranked: List[ProductMatch]) -> Optional[ProductMatch]:
        """Prefer a colour-matching candidate when the #1 FARS hit's colour is
        clearly off and a close-scoring colour match exists. Returns None if
        there's nothing to prefer (caller keeps its existing best)."""
        if not ranked:
            return None
        top = ranked[0]
        # If the query has no colour, or the top already matches colour, keep it.
        if not (self.query_item.color or "").strip():
            return top
        if top.sub_scores.color >= COLOR_PREFERENCE_MIN:
            return top
        for m in ranked:
            if (m.sub_scores.color >= COLOR_PREFERENCE_MIN
                    and (top.fars_score - m.fars_score) <= COLOR_PREFERENCE_FARS_TOLERANCE):
                self.log(
                    f"Colour-aware pick: preferring {m.product.brand} (colour match, "
                    f"{int(m.fars_score*100)}%) over a higher-FARS but off-colour result."
                )
                return m
        return top

    @staticmethod
    def is_presentable(m: ProductMatch) -> bool:
        """Can we honestly show this listing to a shopper?

        Requires a real photo AND a real price. A listing missing either renders
        as a blank grey tile with "—" where the price should be, which is a worse
        outcome than showing one fewer result — it looks broken and it isn't
        actionable. It is also dishonest to call something a "Best match" when we
        could not see it: an imageless candidate never had its visual score
        computed from pixels at all, only from title text.

        This matters most for the DuckDuckGo-routed marketplaces (Savana,
        Meesho), whose listings only get an image and price if page enrichment
        succeeds — and Meesho's product pages currently answer 403 to the HTTP
        client, so without the Tier-2 headless browser they never do."""
        p = m.product
        return bool(p.image_url) and (p.price or 0) > 0

    def _prefer_presentable(self, ranked: List[ProductMatch],
                            best: ProductMatch) -> ProductMatch:
        """Swap the headline pick for a presentable one if a close alternative
        exists. Only gives up ranking quality within a small tolerance — an
        unusable result at 77% is worth less to a shopper than a usable one at
        70%."""
        if self.is_presentable(best):
            return best
        for m in ranked:
            if (self.is_presentable(m)
                    and (best.fars_score - m.fars_score) <= PRESENTABLE_FARS_TOLERANCE):
                self.log(
                    f"Preferring {m.product.brand} on {m.product.marketplace} "
                    f"({int(m.fars_score*100)}%) over a higher-scoring listing with no "
                    f"photo/price."
                )
                return m
        # Nothing usable within tolerance — keep the best and let the UI flag it.
        log.info(f"Best match for {self.query_item.category} has no photo and/or price "
                 f"({best.product.marketplace}); no presentable alternative was close enough.")
        return best

    def _select_diverse(self, ranked: List[ProductMatch], best: ProductMatch) -> List[ProductMatch]:
        """Pick a VARIED set of options instead of one link: the best overall,
        then a cheaper alternative, then a design/visual-led alternative, then
        fill by FARS. Each is tagged with a human label.

        Presentable candidates (real photo + real price) are preferred for every
        slot; unusable ones are only used to fill if nothing else remains."""
        k = self.results_per_item
        picks: List[ProductMatch] = []
        used = set()

        def take(m: Optional[ProductMatch], label: str):
            if m and m.product.url not in used:
                m.label = label
                picks.append(m)
                used.add(m.product.url)

        take(best, "Best match")
        if k == 1:
            return picks

        # Prefer showable listings for the remaining slots.
        pool = [m for m in ranked if m.product.url not in used and self.is_presentable(m)]

        # Budget pick: cheapest among still-good matches that is actually cheaper.
        good = [m for m in pool if (m.product.price or 0) > 0 and m.fars_score >= best.fars_score - BUDGET_PICK_MAX_FARS_DROP]
        if good:
            cheapest = min(good, key=lambda m: m.product.price)
            if (best.product.price or 0) == 0 or cheapest.product.price < (best.product.price or float("inf")):
                take(cheapest, "Budget pick")

        # Design pick: strongest visual/pattern match among the rest (colour may
        # differ). Restricted to presentable listings — a "design match" we have
        # no photo of is a contradiction in terms.
        pool = [m for m in ranked if m.product.url not in used and self.is_presentable(m)]
        if pool and len(picks) < k:
            design = max(pool, key=lambda m: (m.sub_scores.visual, m.sub_scores.pattern))
            take(design, "Design match")

        # Fill remaining slots by FARS order, presentable first. Unusable
        # listings are appended only if there is genuinely nothing else, so a
        # sparse search still returns something rather than nothing.
        for m in ranked:
            if len(picks) >= k:
                break
            if self.is_presentable(m):
                take(m, "Alternative")
        for m in ranked:
            if len(picks) >= k:
                break
            take(m, "Alternative")
        return picks[:k]

    # ------------------------------------------------------------------ #
    # One retrieval round — the reusable primitive.
    #
    # Extracted from execute() so BOTH search strategies can drive the same
    # machinery: the deterministic query ladder (below) and the tool-calling
    # agent (app/planner/agent.py). Keeping one implementation is what makes a
    # ladder-vs-agent A/B meaningful — any difference in the metrics is a
    # difference in the POLICY that chose the queries, not in the scoring.
    # ------------------------------------------------------------------ #

    async def run_round(
        self,
        query: str,
        marketplaces: Optional[List[str]] = None,
        include_index_candidates: bool = False,
    ) -> "RoundOutcome":
        """Execute one search+score round and return what happened.

        The RoundOutcome is deliberately rich: it is the OBSERVATION an agent
        needs to choose its next action. Counting how many candidates each gate
        removed, and which sub-score is holding the best match back, is the
        difference between "try the next hardcoded query" and "the colour never
        matched, so broaden the colour"."""
        outcome = RoundOutcome(query=query,
                               marketplaces=list(marketplaces or self.scrapers.keys()))

        if self.cancelled():
            log.info("Client gone; skipping retrieval round.")
            outcome.cancelled = True
            return outcome

        self._searched.add(self._search_key(query, marketplaces))
        pooled = await self.gather_candidates(query, marketplaces)
        outcome.raw_candidates = len(pooled)

        if include_index_candidates:
            index_candidates = await self.gather_index_candidates()
            outcome.index_candidates = len(index_candidates)
            pooled = index_candidates + pooled

        with self.spans.span("gate", items=len(pooled)):
            after_category = self.apply_gates(pooled)
            outcome.dropped_category = len(pooled) - len(after_category)
            after_price = self.apply_price_gate(after_category)
            outcome.dropped_price = len(after_category) - len(after_price)

            fresh = []
            for p in after_price:
                key = p.url.split("?")[0]
                if key not in self._seen_urls:
                    self._seen_urls.add(key)
                    fresh.append(p)
            outcome.dropped_duplicate = len(after_price) - len(fresh)

        if not fresh:
            self.log(f"'{query}': no new candidates.")
            return outcome

        # Text-attribute pre-scoring, which also applies the gender gate.
        with self.spans.span("gate"):
            gender_ok = []
            for p in fresh:
                pre = calculate_fars_score(self.query_item, p,
                                           visual_sim_score=GATE_PRESCORE_VISUAL)
                if pre.total > 0:
                    gender_ok.append(p)
        outcome.dropped_gender = len(fresh) - len(gender_ok)
        if outcome.dropped_gender:
            self.log(f"Gender filter dropped {outcome.dropped_gender} mismatched products.")
        if not gender_ok:
            return outcome

        using_embeddings = self.crop_bytes is not None and embedding_ranker.is_available()
        self.log(
            f"Visually ranking {len(gender_ok)} candidates with "
            + ("image embeddings..." if using_embeddings else "text heuristics (no crop/embedding model)..."),
            stage="rank",
        )
        ranked = await self.embedding_rank(gender_ok)

        # Fine-grained VLM verification of the top few only.
        verified_scores = await self.vlm_verify(ranked[:VLM_VERIFY_TOP_K])
        outcome.vlm_verified = len(verified_scores)
        if verified_scores:
            self.log(f"Verified the top {len(verified_scores)} candidates in detail with {get_vlm_model()}.",
                     stage="verify")

        with self.spans.span("score", items=len(ranked)):
            for p, visual, img, emb_scored in ranked:
                if p.url in verified_scores:
                    final_visual = verified_scores[p.url]
                    verified = True
                else:
                    final_visual = visual
                    # A raw embedding cosine counts as verification only when decisive.
                    verified = emb_scored and visual >= VISUAL_VERIFIED_MIN

                sub = calculate_fars_score(
                    self.query_item, p,
                    visual_sim_score=final_visual,
                    target_price=(self.price_constraint or {}).get("target"),
                    crop_bytes=self.crop_bytes,
                    product_bytes=img,
                    visual_verified=verified
                )
                match = ProductMatch(product=p, fars_score=sub.total, sub_scores=sub, explanation="")
                self._scored_by_url[p.url] = match
                outcome.scored += 1
                if not outcome.best_this_round or match.fars_score > outcome.best_this_round.fars_score:
                    outcome.best_this_round = match
                if not self.best_overall or match.fars_score > self.best_overall.fars_score:
                    self.best_overall = match

        # Titles the marketplaces actually returned. Shown to the agent because
        # it reveals what the SELLER SIDE thought the query meant — the single
        # most useful signal for reformulating it.
        outcome.sample_titles = [
            f"{m.product.title[:70]} ({int(m.fars_score * 100)}%)"
            for m in sorted((self._scored_by_url[p.url] for p, _, _, _ in ranked[:5]
                             if p.url in self._scored_by_url),
                            key=lambda m: m.fars_score, reverse=True)
        ]

        if outcome.best_this_round:
            self.log(
                f"'{query}' best: {outcome.best_this_round.product.brand} on "
                f"{outcome.best_this_round.product.marketplace} "
                f"- {int(outcome.best_this_round.fars_score*100)}% Match",
                marketplace=outcome.best_this_round.product.marketplace,
                best_score=outcome.best_this_round.fars_score,
                best_match=outcome.best_this_round.product
            )
        return outcome

    def finalize(self) -> Optional[ProductMatch]:
        """Sort the accumulated pool and return the best. Shared by both
        strategies so selection logic can't diverge between them."""
        self.ranked_matches = sorted(self._scored_by_url.values(),
                                     key=lambda m: m.fars_score, reverse=True)
        return self.best_overall

    async def run_ladder(self) -> None:
        """BASELINE retrieval policy: a fixed ladder of query formulations with a
        scalar early stop.

        Deterministic and cheap, and the control the agent is measured against.
        Its limitation is structural: the ladder applies the same steps in the
        same order however the previous round failed, because it cannot see the
        failure. See app/planner/agent.py."""
        self.strategy = "ladder"
        variants = self.build_query_variants()
        self.decision_trace.write("ladder_plan", variants=variants,
                                  marketplaces=list(self.scrapers))

        self.log(
            f"Searching for {self.query_item.category}. "
            f"{len(variants)} query formulations prepared; searching {len(self.scrapers)} marketplaces in parallel."
        )

        skipped = 0
        first_round = True
        ladder_started = time.monotonic()
        for round_no, query in enumerate(variants, start=1):
            if self.cancelled():
                self.log("Client disconnected — stopping the search.")
                break
            # Stop OURSELVES before the planner's outer deadline hard-cancels
            # us: a completed round with best-so-far beats a cancelled round
            # with nothing. Round 1 always runs.
            if (not first_round and self.retrieval_budget_s
                    and time.monotonic() - ladder_started >= self.retrieval_budget_s):
                self.log(
                    f"Retrieval time budget ({int(self.retrieval_budget_s)}s) reached — "
                    f"stopping with the best found so far.")
                break
            # Don't repeat a search the agent already performed before falling
            # back. Deduping RESULTS is not enough: the scraper call is the
            # expensive part, and agent-then-fallback would otherwise do more
            # retrieval than either policy alone.
            if self.already_searched(query):
                skipped += 1
                self.decision_trace.write("ladder_round_skipped", round_no=round_no,
                                          query=query, reason="already searched")
                continue
            self.log(f"Round {round_no}: searching all marketplaces for '{query}'...")
            # Image-first recall from our own catalog index joins the pool once.
            outcome = await self.run_round(query, include_index_candidates=first_round)
            first_round = False
            self.decision_trace.write(
                "ladder_round", round_no=round_no, query=query,
                observation=outcome.as_observation(self.best_overall) if outcome else None)

            if self.best_overall and self.best_overall.fars_score >= self.confidence_threshold:
                self.log(
                    f"Confidence threshold reached ({int(self.best_overall.fars_score*100)}% >= "
                    f"{int(self.confidence_threshold*100)}%). Early stopping search.",
                    best_score=self.best_overall.fars_score,
                    best_match=self.best_overall.product
                )
                break
            elif round_no < len(variants):
                current = int(self.best_overall.fars_score * 100) if self.best_overall else 0
                self.log(
                    f"Confidence {current}% below target threshold of {int(self.confidence_threshold*100)}%. "
                    f"Reformulating query and searching again..."
                )
        if skipped:
            self.log(f"Skipped {skipped} ladder quer{'y' if skipped == 1 else 'ies'} "
                     f"already searched by the agent.")

    async def run_agent(self) -> bool:
        """AGENT retrieval policy: the model chooses each next action from what
        the previous round returned.

        Returns True if the agent produced candidates. False means it could not
        run (no VLM, provider without tool-calling support, or an error) or found
        nothing — the caller then runs the ladder, so the agent is strictly
        additive and can never leave the product worse than the baseline."""
        try:
            from app.planner.agent import AGENT_DEADLINE_S, RetrievalAgent
            # Budget derived from what the planner allocated, not a fixed constant.
            deadline = self.retrieval_budget_s or AGENT_DEADLINE_S
            agent = RetrievalAgent(self, deadline_s=deadline)
            result = await agent.run()
            return result is not None
        except Exception as e:
            log.warning(f"Agent policy failed ({e}); falling back to the ladder.")
            return False

    async def execute(self) -> Optional[ProductMatch]:
        """Retrieve, then rank, select and explain.

        Which retrieval POLICY runs is chosen by `search_strategy`; everything
        after retrieval is shared, so a ladder-vs-agent comparison measures the
        policy and nothing else."""
        it = self.query_item
        self.decision_trace.write(
            "search_start", strategy_requested=self.search_strategy,
            item={"category": it.category, "color": it.color, "gender": it.gender,
                  "pattern": it.pattern, "fabric": it.fabric},
            has_crop=bool(self.crop_bytes), threshold=self.confidence_threshold,
            replay=replay_mode())

        if self.search_strategy == "agent":
            produced = await self.run_agent()
            if not produced:
                # Fallback keeps whatever the agent did find in the pool.
                self.strategy = "agent+ladder-fallback"
                self.decision_trace.write("fallback_to_ladder",
                                          best_fars=self.best_overall.fars_score
                                          if self.best_overall else None)
                self.log("Falling back to the deterministic query ladder.")
                await self.run_ladder()
                self.strategy = "agent+ladder-fallback"
        else:
            await self.run_ladder()

        best_overall = self.finalize()

        # Colour-aware final pick: if the top FARS match has a clearly wrong /
        # unknown colour, prefer a colour-matching candidate that is nearly as
        # good (within 0.12 FARS). Honors "at least match the colour if the exact
        # piece isn't found" without discarding a strong exact match.
        best_overall = self._select_color_aware(self.ranked_matches) or best_overall
        # Then prefer a listing we can actually display (photo + price).
        if best_overall:
            best_overall = self._prefer_presentable(self.ranked_matches, best_overall)

        if best_overall:
            self.log("Retrieval complete. Selecting a varied set of options...")
            self.top_results = self._select_diverse(self.ranked_matches, best_overall)

            # Explanations: full (VLM if configured) for the #1 pick, fast
            # honest fallback for the alternatives so we don't add API latency.
            runner_up = next((m for m in self.ranked_matches
                              if m.product.url != self.top_results[0].product.url), None)
            with self.spans.span("explain", items=len(self.top_results)):
                for i, m in enumerate(self.top_results):
                    if i == 0:
                        m.explanation = await self.generate_explanation(m, runner_up)
                    else:
                        m.explanation = self._honest_fallback(m)

            best_overall = self.top_results[0]
            labels = ", ".join(f"{m.label} ({int(m.fars_score*100)}%)" for m in self.top_results)
            self.log(
                f"Returning {len(self.top_results)} options: {labels}.",
                best_score=best_overall.fars_score,
                best_match=best_overall.product
            )
        else:
            self.top_results = []
            self.log("Worker failed to retrieve any product matches.")

        self.decision_trace.write(
            "search_end", strategy=self.strategy, searches_run=len(self._searched),
            pool_size=len(self.ranked_matches),
            best_url=best_overall.product.url if best_overall else None,
            best_marketplace=best_overall.product.marketplace if best_overall else None,
            best_fars=best_overall.fars_score if best_overall else None,
            replay_misses=self.replay_misses)
        return best_overall
