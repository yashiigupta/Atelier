"""
Garment segmentation via FASHN Human Parser (SegFormer-B4, 18 classes).

Role in the pipeline (hybrid decomposition):
- FASHN answers "WHERE is each garment" with pixel-level masks.
- the VLM keeps answering "WHAT is it" (attributes, Indian-wear set grouping,
  gender, user hints) — a parser's Western label taxonomy (top/pants/dress)
  cannot do that.

The masks produce tight, background-free crops for the embedding model / VLM
verification, so visual similarity compares garment-to-garment instead of
scene-to-garment. Falls back gracefully: if the model is unavailable or the
mask is too small, callers keep the plain bounding-box crop.
"""

import asyncio
import io
from typing import Dict, List, Optional, Tuple
from PIL import Image

from app.schemas.fashion import ClothingItem

from app.core.logging_config import get_logger

log = get_logger(__name__)

# Reference RGB values for naming a garment's dominant color locally (used by
# the FASHN-only fallback when no VLM is available). Names align with FARS
# COLOR_SYNONYMS base families.
NAMED_COLORS = {
    "white": (245, 245, 245), "black": (28, 28, 30), "grey": (128, 128, 128),
    "red": (200, 30, 30), "maroon": (128, 20, 40), "pink": (240, 120, 170),
    "orange": (230, 120, 30), "rust orange": (183, 65, 14), "beige": (225, 200, 160),
    "brown": (110, 70, 40), "yellow": (230, 200, 45), "mustard": (200, 160, 30),
    "green": (45, 140, 65), "olive": (110, 110, 45), "teal": (25, 128, 128),
    "blue": (45, 75, 185), "navy": (25, 35, 85), "indigo": (55, 60, 130),
    "purple": (120, 60, 160), "lavender": (185, 155, 220), "cream": (250, 240, 205),
    "gold": (200, 165, 45),
}

# Map a FASHN parser label to a coarse, searchable garment category. Coarser
# than a VLM (can't tell shirt vs kurti), but good enough to seed retrieval;
# the user can refine it in the component editor.
LABEL_TO_CATEGORY = {
    "dress": "Kurta Set",   # Indian wear most often segments as 'dress'
    "top": "Top",
    "pants": "Trousers",
    "skirt": "Skirt",
    "feet": "Footwear",
    "bag": "Handbag",
    "hat": "Hat",
}

MODEL_ID = "fashn-ai/fashn-human-parser"

_MODEL = None
_PROCESSOR = None
_DEVICE = "cpu"
_LOAD_FAILED = False

# FASHN's 18 classes, index -> label (order defined by the model config)
# Resolved dynamically from model.config.id2label at load time.

# Which parser labels make up each of our query categories.
# Indian coordinated sets span several parser classes on purpose.
CATEGORY_LABEL_GROUPS = {
    "kurta set": {"top", "dress", "pants", "skirt", "scarf"},
    "co-ord set": {"top", "pants", "skirt", "dress"},
    "kurti": {"top", "dress"},
    "kurta": {"top", "dress"},
    "dress": {"dress", "top", "skirt"},
    "saree": {"dress", "scarf", "top", "skirt"},
    "lehenga": {"skirt", "dress", "top", "scarf"},
    "dupatta": {"scarf"},
    "shirt": {"top"},
    "t-shirt": {"top"},
    "top": {"top"},
    "blouse": {"top"},
    "jacket": {"top"},
    "blazer": {"top"},
    "sweater": {"top"},
    "jeans": {"pants"},
    "trousers": {"pants"},
    "pants": {"pants"},
    "shorts": {"pants"},
    "skirt": {"skirt"},
    "sandals": {"feet"},
    "heels": {"feet"},
    "shoes": {"feet"},
    "sneakers": {"feet"},
    "loafers": {"feet"},
    "handbag": {"bag"},
    "bag": {"bag"},
    "hat": {"hat"},
    "cap": {"hat"},
    "belt": {"belt"},
    "scarf": {"scarf"},
    "jewelry": {"jewelry"},
    "earrings": {"jewelry"},
    "necklace": {"jewelry"},
    "sunglasses": {"glasses"},
    "glasses": {"glasses"},
}

# Minimum fraction of the image a mask must cover to be trusted
MIN_MASK_FRACTION = 0.005

# FASHN is a HUMAN parser: on a product-only photo (no person in frame) it
# still emits confident garment masks, but they are patchy garbage that
# white-out chunks of the product. Only trust masks when the parse also found
# person evidence (skin/face/hair/limbs) covering at least this fraction.
PERSON_LABELS = {"face", "hair", "skin", "arms", "legs", "hands",
                 "left arm", "right arm", "left leg", "right leg"}
MIN_PERSON_FRACTION = 0.01


def _load_model():
    global _MODEL, _PROCESSOR, _DEVICE, _LOAD_FAILED
    if _MODEL is not None or _LOAD_FAILED:
        return
    try:
        import torch
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        _MODEL = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID)
        _PROCESSOR = SegformerImageProcessor.from_pretrained(MODEL_ID)
        if torch.backends.mps.is_available():
            _DEVICE = "mps"
        _MODEL = _MODEL.to(_DEVICE).eval()
        log.info(f"Segmentation: loaded {MODEL_ID} on {_DEVICE}")
    except Exception as e:
        log.warning(f"Segmentation: disabled ({e})")
        _MODEL = None
        _PROCESSOR = None
        _LOAD_FAILED = True


def is_available() -> bool:
    _load_model()
    return _MODEL is not None


def labels_for_category(category: str) -> set:
    cat = category.lower().strip()
    if cat in CATEGORY_LABEL_GROUPS:
        return CATEGORY_LABEL_GROUPS[cat]
    for key, labels in CATEGORY_LABEL_GROUPS.items():
        if key in cat:
            return labels
    # Unknown category: any garment class
    return {"top", "dress", "pants", "skirt", "scarf"}


def _parse_sync(pil_img: Image.Image):
    """Runs the parser and returns a per-pixel label-name map at the original
    image resolution, or None on failure."""
    _load_model()
    if _MODEL is None:
        return None
    try:
        import torch

        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")

        with torch.no_grad():
            inputs = _PROCESSOR(images=pil_img, return_tensors="pt").to(_DEVICE)
            logits = _MODEL(**inputs).logits  # (1, C, h, w)
            upsampled = torch.nn.functional.interpolate(
                logits, size=(pil_img.height, pil_img.width),
                mode="bilinear", align_corners=False
            )
            label_ids = upsampled.argmax(dim=1)[0].cpu().numpy()

        id2label = {int(k): v.lower() for k, v in _MODEL.config.id2label.items()}
        return label_ids, id2label
    except Exception as e:
        log.warning(f"Segmentation parse failed: {e}")
        return None


class OutfitSegmentation:
    """Parses one image once and serves garment-masked crops per category."""

    def __init__(self, image_bytes: bytes):
        self.pil_img = Image.open(io.BytesIO(image_bytes))
        if self.pil_img.mode != "RGB":
            self.pil_img = self.pil_img.convert("RGB")
        self._label_ids = None
        self._id2label = None
        self._parsed = False

    async def parse(self) -> bool:
        if self._parsed:
            return self._label_ids is not None
        self._parsed = True
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, _parse_sync, self.pil_img)
        if result is None:
            return False
        self._label_ids, self._id2label = result
        return True

    def label_coverage(self) -> Dict[str, float]:
        """Fraction of image pixels per detected label (for diagnostics)."""
        if self._label_ids is None:
            return {}
        import numpy as np
        total = self._label_ids.size
        out = {}
        for label_id, name in self._id2label.items():
            frac = float((self._label_ids == label_id).sum()) / total
            if frac > 0.001:
                out[name] = round(frac, 4)
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def person_fraction(self) -> float:
        """Fraction of image pixels belonging to person-evidence labels."""
        if self._label_ids is None:
            return 0.0
        coverage = self.label_coverage()
        return sum(frac for name, frac in coverage.items()
                   if name.lower() in PERSON_LABELS)

    def crop_for_category(
        self,
        category: str,
        bounding_box: Optional[List[float]] = None,
        pad_frac: float = 0.03,
        white_background: bool = True
    ) -> Optional[bytes]:
        """Returns a tight, background-free JPEG crop of the garment(s)
        matching `category`. bounding_box ([ymin,xmin,ymax,xmax], normalized)
        restricts which region's pixels count (to pick the right instance in
        multi-person / multi-garment images). None if the mask is too small,
        or if no person is in frame (product-only photos get garbage masks —
        callers should fall back to the plain image)."""
        if self._label_ids is None:
            return None
        if self.person_fraction() < MIN_PERSON_FRACTION:
            log.info("segmentation: no person evidence in frame — "
                     "refusing mask crop (product photo?)")
            return None
        import numpy as np

        target_labels = labels_for_category(category)
        target_ids = {i for i, name in self._id2label.items() if name in target_labels}
        if not target_ids:
            return None

        mask = np.isin(self._label_ids, list(target_ids))

        h, w = mask.shape
        if bounding_box:
            ymin, xmin, ymax, xmax = bounding_box
            # Pad the VLM-supplied box generously — it is approximate
            pad_y, pad_x = 0.10, 0.10
            y0 = max(0, int((ymin - pad_y) * h))
            y1 = min(h, int((ymax + pad_y) * h))
            x0 = max(0, int((xmin - pad_x) * w))
            x1 = min(w, int((xmax + pad_x) * w))
            region = np.zeros_like(mask)
            region[y0:y1, x0:x1] = True
            mask = mask & region

        if mask.sum() < MIN_MASK_FRACTION * mask.size:
            return None

        ys, xs = np.where(mask)
        pad_h, pad_w = int(pad_frac * h), int(pad_frac * w)
        top = max(0, ys.min() - pad_h)
        bottom = min(h, ys.max() + pad_h)
        left = max(0, xs.min() - pad_w)
        right = min(w, xs.max() + pad_w)

        img_arr = np.array(self.pil_img)
        if white_background:
            out = np.full_like(img_arr, 255)
            out[mask] = img_arr[mask]
        else:
            out = img_arr

        crop = Image.fromarray(out[top:bottom, left:right])
        buffered = io.BytesIO()
        crop.save(buffered, format="JPEG", quality=90)
        return buffered.getvalue()

    def _dominant_color_name(self, mask) -> str:
        """Names the dominant color of the masked garment pixels by nearest
        reference RGB. Trims extremes so white product backgrounds / dark
        shadows don't dominate the average."""
        import numpy as np
        img_arr = np.array(self.pil_img)
        pixels = img_arr[mask]
        if len(pixels) == 0:
            return ""
        # Drop near-white and near-black pixels (background / deep shadow)
        brightness = pixels.mean(axis=1)
        keep = (brightness > 30) & (brightness < 230)
        if keep.sum() > 50:
            pixels = pixels[keep]
        mean_rgb = pixels.mean(axis=0)
        best_name, best_dist = "", 1e9
        for name, ref in NAMED_COLORS.items():
            d = sum((float(a) - b) ** 2 for a, b in zip(mean_rgb, ref))
            if d < best_dist:
                best_dist, best_name = d, name
        return best_name

    def derive_items(self) -> List[ClothingItem]:
        """LOCAL fallback decomposition (no VLM). Builds ClothingItems straight
        from FASHN masks: category from the label, color from the masked crop's
        dominant RGB, bounding box from the mask extent. Coarse on attributes
        (no fabric/pattern/sleeve), but needs zero API calls — so the pipeline
        never hard-fails on VLM quota. Users can refine in the editor."""
        if self._label_ids is None:
            return []
        import numpy as np

        h, w = self._label_ids.shape
        # Which garment labels are present with meaningful coverage
        present = []
        for label_id, name in self._id2label.items():
            if name not in LABEL_TO_CATEGORY:
                continue
            mask = self._label_ids == label_id
            frac = mask.sum() / mask.size
            if frac >= MIN_MASK_FRACTION:
                present.append((name, mask))

        # If both 'top' and 'dress' fire, prefer the larger — Indian sets and
        # dresses often trigger both; keeping both would double-count.
        names_present = {n for n, _ in present}
        if "dress" in names_present and "top" in names_present:
            top_area = next(m.sum() for n, m in present if n == "top")
            dress_area = next(m.sum() for n, m in present if n == "dress")
            drop = "top" if dress_area >= top_area else "dress"
            present = [(n, m) for n, m in present if n != drop]

        items: List[ClothingItem] = []
        for name, mask in present:
            ys, xs = np.where(mask)
            bbox = [
                float(ys.min() / h), float(xs.min() / w),
                float(ys.max() / h), float(xs.max() / w),
            ]
            items.append(ClothingItem(
                id=len(items) + 1,
                category=LABEL_TO_CATEGORY[name],
                color=self._dominant_color_name(mask),
                confidence=0.5,           # local guess, not a VLM detection
                bounding_box=bbox,
                gender="Women",           # unknown; user can change in editor
            ))

        # Order top-to-bottom by bbox top edge
        items.sort(key=lambda it: it.bounding_box[0])
        for idx, it in enumerate(items):
            it.id = idx + 1
        return items


async def warmup():
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _load_model)
