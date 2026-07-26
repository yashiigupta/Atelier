"""
IndexVisualSource — image-first retrieval over our OWN catalog index.

Given the query crop, it embeds it with the SAME model that built the index and
returns the nearest catalog products as `Product` candidates. These flow into
the worker's normal candidate pool, so FARS ranking / gates / explanations are
unchanged — the index just gives image-first RECALL that text search can't.

Design goals:
- Zero hard dependency: if no index has been built, `get_default_source()`
  returns None and the pipeline behaves exactly as before.
- Model-consistency guard: if the index was built with a different embedding
  model than the one now active, we refuse to use it (cosine across models is
  meaningless) and log why.
"""

import os
from typing import List, Optional

from app.schemas.fashion import ClothingItem, Product
from app.tools.ranking import embedding_ranker
from app.tools.search.visual.catalog_index import CatalogIndex

from app.core.logging_config import get_logger

log = get_logger(__name__)

# Default on-disk location for the built index (see scripts/build_index.py).
# Was a hand-rolled five-level ".." walk that needed a comment to explain the
# count — which is the tell that it should not have been hand-rolled.
from app.core.paths import CATALOG_INDEX_DIR

DEFAULT_INDEX_DIR = CATALOG_INDEX_DIR


class VisualRetrievalSource:
    """Interface: turn a query crop into candidate purchasable products by
    image similarity. Implemented by the local index today; a hosted vector DB
    or an external visual-search API could implement the same contract later."""

    name: str = "visual"

    async def search_by_image(self, crop_bytes: bytes, item: ClothingItem, limit: int = 40) -> List[Product]:
        raise NotImplementedError


def _meta_to_product(m: dict) -> Optional[Product]:
    try:
        return Product(
            title=m.get("title", "") or "",
            brand=m.get("brand", "") or "Seller",
            price=float(m.get("price", 0) or 0),
            url=m.get("url", "") or "",
            image_url=m.get("image_url", "") or "",
            marketplace=m.get("marketplace", "") or "Catalog",
            availability=bool(m.get("availability", True)),
        )
    except Exception:
        return None


class IndexVisualSource(VisualRetrievalSource):
    name = "catalog-index"

    def __init__(self, index_dir: str = DEFAULT_INDEX_DIR):
        self.index_dir = index_dir
        self._index: Optional[CatalogIndex] = None
        self._loaded = False
        self._disabled_reason: Optional[str] = None

    def _load(self):
        if self._loaded:
            return
        self._loaded = True
        try:
            self._index = CatalogIndex.load(self.index_dir)
            if self._index is None:
                self._disabled_reason = f"no index at {self.index_dir}"
        except Exception as e:
            self._index = None
            self._disabled_reason = f"index load failed: {e}"

    def is_available(self) -> bool:
        self._load()
        return self._index is not None and self._index.count() > 0

    async def search_by_image(self, crop_bytes: bytes, item: ClothingItem, limit: int = 40) -> List[Product]:
        self._load()
        if self._index is None:
            return []
        if not crop_bytes:
            return []

        # Model-consistency guard: index vectors MUST come from the active model.
        # Cosine similarity across two different embedding spaces is meaningless,
        # and the result carries 35% of the FARS weight — so a mismatch doesn't
        # degrade the ranking, it randomises it.
        #
        # This now FAILS CLOSED. It used to read
        #     if self._index.model_id and active and self._index.model_id != active
        # so an index with NO model_id skipped the check entirely and was queried
        # with whatever model happened to be active. That is the same defect that
        # silently disabled the visual calibration (a missing "model" key made its
        # guard fall through), except inverted into the more dangerous direction:
        # the calibration rejected an unstamped file, this ACCEPTED one.
        active = embedding_ranker.active_model_id()
        if not self._index.model_id:
            log.warning(
                f"IndexVisualSource: index at {self.index_dir} does not record which "
                f"embedding model built it, so it cannot be verified against the active "
                f"model ('{active}'). Skipping it — rebuild with build_index.py."
            )
            return []
        if active and self._index.model_id != active:
            log.warning(
                f"IndexVisualSource: index built with '{self._index.model_id}' but active model "
                f"is '{active}'. Skipping index (rebuild it with build_index.py)."
            )
            return []

        query_vec = await embedding_ranker.embed_image(crop_bytes)
        if query_vec is None:
            return []

        hits = self._index.search(query_vec, k=limit)
        products: List[Product] = []
        for idx, _score in hits:
            p = _meta_to_product(self._index.meta_at(idx))
            if p and p.url and p.image_url:
                products.append(p)
        return products


_DEFAULT_SOURCE: Optional[IndexVisualSource] = None
_DEFAULT_CHECKED = False
_OVERRIDE_ENABLED: Optional[bool] = None  # None = follow env; True/False = force


def set_enabled(flag: Optional[bool]):
    """Runtime override for whether the index is used. None restores env-based
    behaviour. Used by the A/B benchmark (index on vs off) and after a refresh.
    Clears the cached source so the change takes effect immediately."""
    global _OVERRIDE_ENABLED, _DEFAULT_CHECKED, _DEFAULT_SOURCE
    _OVERRIDE_ENABLED = flag
    _DEFAULT_CHECKED = False
    _DEFAULT_SOURCE = None


def reset_default_source():
    """Forget the cached source so a freshly (re)built index is picked up
    without a server restart."""
    global _DEFAULT_CHECKED, _DEFAULT_SOURCE
    _DEFAULT_CHECKED = False
    _DEFAULT_SOURCE = None


def get_default_source() -> Optional[IndexVisualSource]:
    """Returns a ready IndexVisualSource if an index exists on disk and the
    feature isn't disabled; otherwise None (pipeline stays text-only)."""
    global _DEFAULT_SOURCE, _DEFAULT_CHECKED
    # Explicit override wins over env
    if _OVERRIDE_ENABLED is False:
        return None
    if _OVERRIDE_ENABLED is None and os.environ.get("FSA_DISABLE_INDEX") == "1":
        return None
    if _DEFAULT_CHECKED:
        return _DEFAULT_SOURCE
    _DEFAULT_CHECKED = True
    src = IndexVisualSource()
    if src.is_available():
        man = CatalogIndex.manifest(src.index_dir) or {}
        log.info(f"IndexVisualSource: enabled — {man.get('count')} products, model {man.get('model_id')}.")
        _DEFAULT_SOURCE = src
    else:
        log.info(f"IndexVisualSource: disabled ({src._disabled_reason}).")
        _DEFAULT_SOURCE = None
    return _DEFAULT_SOURCE
