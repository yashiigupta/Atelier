from typing import Optional, List
from pydantic import BaseModel


class ClothingItem(BaseModel):
    id: int
    category: str
    color: str
    fabric: Optional[str] = None
    pattern: Optional[str] = None
    fit: Optional[str] = None
    sleeve: Optional[str] = None
    neckline: Optional[str] = None
    length: Optional[str] = None
    confidence: float = 1.0
    bounding_box: Optional[List[float]] = None  # [ymin, xmin, ymax, xmax] (0.0 to 1.0)
    gender: Optional[str] = "Women"
    keywords: Optional[str] = None  # distinctive descriptors to search verbatim (e.g. "japanese text")


class OutfitAnalysis(BaseModel):
    items: List[ClothingItem]


class Product(BaseModel):
    title: str
    brand: str
    price: float
    url: str
    image_url: str
    marketplace: str
    availability: bool = True


class FARSSubScores(BaseModel):
    visual: float  # 35%
    color: float   # 20%
    fabric: float  # 15%
    pattern: float # 10%
    fit: float     # 10%
    price: float   # 5%
    availability: float # 5%
    total: float
    color_assessable: bool = True
    fabric_assessable: bool = True
    pattern_assessable: bool = True
    fit_assessable: bool = True
    price_assessable: bool = True


class ProductMatch(BaseModel):
    product: Product
    fars_score: float
    sub_scores: FARSSubScores
    explanation: str
    label: Optional[str] = None  # "Best match" | "Budget pick" | "Design match" | ...


# The SSE event names the planner emits, in rough lifecycle order. Kept as a
# plain tuple rather than a Pydantic model: there used to be a
# `SearchProgressEvent` model here that nothing constructed — planner.py builds
# raw dicts — and because the contract was never enforced it drifted. It listed
# five events while the planner emitted six, and the extra one
# ("decomposition_complete") was unhandled by the frontend. A list the emitter
# actually asserts against is worth more than a model nobody instantiates.
SSE_EVENTS = (
    "decomposing",
    "decomposition_complete",
    "worker_spawned",
    "worker_update",
    "worker_finished",
    "finished",
    "error",
)