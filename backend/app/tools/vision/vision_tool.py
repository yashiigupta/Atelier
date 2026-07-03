import base64
import json
import io
from PIL import Image
from fastapi import UploadFile
from typing import List

from app.schemas.fashion import ClothingItem, OutfitAnalysis
from app.core.config import get_openai_client, get_vlm_model
from app.core.vlm_breaker import vlm_chat, vlm_ready

from app.core.logging_config import get_logger

log = get_logger(__name__)

# Categories that form a coordinated Indian-wear set when they appear together
SET_TOP_KEYWORDS = ("kurta", "kurti", "anarkali")
SET_BOTTOM_KEYWORDS = ("trouser", "palazzo", "pant", "salwar", "churidar", "sharara", "legging")
SET_EXTRA_KEYWORDS = ("dupatta", "stole", "chunni")

from app.tools.ranking.fars import COLOR_SYNONYMS


def _base_color(color: str) -> str:
    c = (color or "").lower().strip()
    for key, syns in COLOR_SYNONYMS.items():
        if key in c:
            return key
        for syn in syns:
            if syn in c:
                return key
    return c


def _colors_related(c1: str, c2: str) -> bool:
    b1, b2 = _base_color(c1), _base_color(c2)
    return bool(b1) and (b1 == b2 or b1 in b2 or b2 in b1)


def _x_overlap(b1, b2) -> bool:
    """Do two normalized boxes [ymin,xmin,ymax,xmax] overlap horizontally?
    A top and its matching bottom sit in roughly the same horizontal band."""
    if not b1 or not b2:
        return True  # unknown geometry -> don't block the merge
    left = max(b1[1], b2[1])
    right = min(b1[3], b2[3])
    return (right - left) > 0.02


def _is_below(anchor_box, item_box) -> bool:
    """Is item vertically below/stacked-under the anchor (as a bottom worn
    under a kurta would be), sharing the same horizontal band?"""
    if not anchor_box or not item_box:
        return True
    anchor_mid_y = (anchor_box[0] + anchor_box[2]) / 2
    item_mid_y = (item_box[0] + item_box[2]) / 2
    return item_mid_y >= anchor_mid_y and _x_overlap(anchor_box, item_box)


def merge_coordinated_sets(items: List[ClothingItem]) -> List[ClothingItem]:
    """Deterministic safety net: when the model splits a coordinated Indian set
    into separate kurta / bottom / dupatta pieces, merge them back into one
    'Kurta Set' (they are sold as a single product).

    Key change vs. the old logic: we NO LONGER require the pieces to share a
    color family. Sellers/VLMs often name a set's pieces with different color
    words ('Rust' top, 'Orange' bottom, 'Cream' dupatta), which used to defeat
    the merge and leak separate pieces. For ethnic wear the strong signals are
    (1) an ethnic bottom (palazzo/salwar/churidar/kurta-pant) sitting BELOW an
    ethnic top, and (2) the presence of a dupatta — either implies a set. A
    matching color family is treated as an extra confirmation, not a gate.
    Note: plain 'jeans' is intentionally NOT a set bottom, so a kurti worn with
    jeans stays two items."""
    def kind(item: ClothingItem) -> str:
        cat = item.category.lower()
        if "set" in cat:
            return "set"
        if any(k in cat for k in SET_TOP_KEYWORDS):
            return "top"
        if any(k in cat for k in SET_BOTTOM_KEYWORDS):
            return "bottom"
        if any(k in cat for k in SET_EXTRA_KEYWORDS):
            return "extra"
        return "other"

    tops = [i for i in items if kind(i) == "top"]
    if not tops:
        return items

    anchor = tops[0]
    # A dupatta anywhere in the outfit strongly implies the whole thing is a set
    dupatta_present = any(kind(i) == "extra" for i in items)

    group = [anchor]
    for item in items:
        if item is anchor:
            continue
        k = kind(item)
        if k == "extra":
            # Dupatta / stole always belongs to the set
            group.append(item)
        elif k == "bottom":
            # Merge an ethnic bottom if it's stacked under the top, colors are
            # related, or a dupatta confirms this is a coordinated set.
            if (_is_below(anchor.bounding_box, item.bounding_box)
                    or _colors_related(anchor.color, item.color)
                    or dupatta_present):
                group.append(item)

    if len(group) < 2:
        return items

    # Union bounding box of the whole set
    boxes = [i.bounding_box for i in group if i.bounding_box]
    union_box = None
    if boxes:
        union_box = [
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            max(b[2] for b in boxes),
            max(b[3] for b in boxes),
        ]

    merged = ClothingItem(
        id=anchor.id,
        category="Kurta Set",
        color=anchor.color,
        fabric=anchor.fabric,
        pattern=anchor.pattern,
        fit=anchor.fit,
        sleeve=anchor.sleeve,
        neckline=anchor.neckline,
        length=anchor.length,
        confidence=min(i.confidence for i in group),
        bounding_box=union_box,
        gender=anchor.gender
    )

    grouped_ids = {i.id for i in group}
    result = []
    inserted = False
    for item in items:
        if item.id in grouped_ids:
            if not inserted:
                result.append(merged)
                inserted = True
            continue
        result.append(item)

    log.info(f"VisionTool: merged {len(group)} coordinated pieces into one 'Kurta Set'.")
    return result


class VisionTool:
    async def analyze_image(self, file_bytes: bytes, hint: str = None) -> OutfitAnalysis:
        """Decompose an outfit photo into clothing items.

        Takes BYTES, not an UploadFile: the caller is responsible for reading and
        validating the upload (see app.core.security.read_image_upload). This used
        to take the UploadFile and read it here, while the planner read the very
        same file again for cropping — so every request buffered the image twice,
        and there was no single place to enforce a size or type limit."""
        client = get_openai_client()

        if not client:
            log.warning("VisionTool: No VLM client configured. Using local FASHN-only decomposition.")
            return await self.local_fallback(file_bytes)

        if not vlm_ready():
            # Provider already refused for quota. Going straight to the local
            # parser avoids re-encoding the image to base64 and then waiting
            # several seconds to be told no again.
            log.info("VisionTool: VLM rate-limited; decomposing locally with FASHN.")
            fallback = await self.local_fallback(file_bytes)
            if fallback.items:
                return fallback

        try:
            image = Image.open(io.BytesIO(file_bytes))
            if image.mode != "RGB":
                image = image.convert("RGB")
                
            image.thumbnail((1024, 1024))
            
            buffered = io.BytesIO()
            image.save(buffered, format="JPEG", quality=85)
            img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
            
            hint_block = ""
            if hint and hint.strip():
                hint_block = (
                    "USER GUIDANCE (highest priority): The shopper described what they want searched:\n"
                    f'"{hint.strip()}"\n'
                    "Only include the items the shopper described (plus nothing else), and use their wording "
                    "to resolve ambiguity about color, category or which person in the image to focus on.\n\n"
                )

            prompt = (
                "You are an expert fashion analyst specializing in Indian wear and global fashion.\n\n"
                + hint_block +
                "CRITICAL INSTRUCTIONS:\n"
                "1. INDIAN WEAR & SET DETECTION: If the person is wearing a matching/coordinated set, such as a 'Kurta Set' "
                "(matching Kurta + Trousers/Salwar, and optionally Dupatta) or a 'Co-ord Set' (matching top and bottom), "
                "do NOT decompose it into separate pieces (like separate Kurti and separate trousers). Instead, group them "
                "under a single unified item with category 'Kurta Set' or 'Co-ord Set'. This is vital because these items "
                "are sold together as a single product on marketplaces.\n"
                "2. SPATIAL ID SORTING: Assign IDs and sort the returned items list in strict order from top-to-bottom "
                "(head-to-toe) based on their vertical position in the image. For example, a hat or jacket should be first (ID 1), "
                "a unified Kurta Set next (ID 2), and footwear last (ID 3). This prevents bounding boxes and crops from getting swapped.\n"
                "3. ACCURATE BOUNDING BOXES: Ensure the normalized bounding box [ymin, xmin, ymax, xmax] (values between 0.0 and 1.0) "
                "captures the clothing item precisely. ymin must represent the topmost boundary and ymax the bottommost boundary of the item.\n\n"
                "For each detected item, return a JSON object with these fields:\n"
                "- 'id': sequential integer starting from 1 (sorted top-to-bottom).\n"
                "- 'category': 'Kurta Set', 'Co-ord Set', 'Kurti', 'Jeans', 'Sandals', 'Shirt', 'T-shirt', 'Trousers', 'Dress', 'Heels', etc.\n"
                "- 'color': Dominant color of the item (e.g., 'Lavender', 'Blue', 'Brown').\n"
                "- 'fabric': Fabric/material (e.g., 'Cotton', 'Denim', 'Silk', 'Leather') if visible, else null.\n"
                "- 'pattern': Pattern style (e.g., 'Floral', 'Solid', 'Striped', 'Chikankari', 'Printed') if visible, else null.\n"
                "- 'fit': Fit type (e.g., 'Straight', 'Slim', 'Oversized', 'Regular') if visible, else null.\n"
                "- 'sleeve': Sleeve length (e.g., 'Three Quarter', 'Full', 'Short', 'Sleeveless') if visible, else null.\n"
                "- 'neckline': Neckline type (e.g., 'Round', 'V-Neck', 'Collar') if visible, else null.\n"
                "- 'length': Length (e.g., 'Calf', 'Ankle', 'Knee', 'Crop', 'Regular') if visible, else null.\n"
                "- 'confidence': Float between 0.0 and 1.0 representing your detection confidence.\n"
                "- 'bounding_box': [ymin, xmin, ymax, xmax] normalized float coordinates.\n"
                "- 'gender': Target gender, either 'Women', 'Men', or 'Unisex' based on styling.\n\n"
                "Return ONLY a JSON object matching this schema:\n"
                "{\n"
                "  \"items\": [\n"
                "    { ...clothing_item_fields... }\n"
                "  ]\n"
                "}"
            )
            
            response = await vlm_chat(
                client,
                model=get_vlm_model(),
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{img_str}"
                                }
                            }
                        ]
                    }
                ],
                response_format={"type": "json_object"},
                timeout=25
            )
            
            res_text = response.choices[0].message.content
            log.debug(f"VisionTool: raw VLM response: {res_text}")
            data = json.loads(res_text)
            
            # Map JSON to OutfitAnalysis
            items = []
            for item_data in data.get("items", []):
                items.append(ClothingItem(**item_data))
                
            if not items:
                raise ValueError("No items parsed from vision response")

            # Deterministic safety net: re-merge coordinated Indian-wear sets
            # if the model split them into separate pieces.
            items = merge_coordinated_sets(items)

            # Perform a final sorting check on the backend to guarantee ID spatial ordering
            items.sort(key=lambda x: x.bounding_box[0] if x.bounding_box else 0)
            for idx, item in enumerate(items):
                item.id = idx + 1

            return OutfitAnalysis(items=items)
            
        except Exception as e:
            # VLM failed (quota/rate-limit/network). Don't hard-fail the whole
            # pipeline — decompose locally with FASHN so we still return matches.
            log.warning(f"VisionTool: VLM decomposition failed ({e}). Falling back to local FASHN decomposition.")
            fallback = await self.local_fallback(file_bytes)
            if fallback.items:
                return fallback
            raise e

    async def decompose_text(self, text: str) -> OutfitAnalysis:
        """Break a free-text request into independent items (no image). Uses the
        VLM when available for nuanced parsing, else a deterministic local parser."""
        from app.tools.vision.text_decompose import decompose_text_local

        client = get_openai_client()
        if client and vlm_ready():
            try:
                prompt = (
                    "Break this shopping request into INDEPENDENT clothing items. "
                    "Return ONLY JSON {\"items\":[...]} where each item has: id (int from 1), "
                    "category (e.g. 'T-shirt','Jeans','Shoes','Kurta Set','Dress','Heels'), "
                    "color (dominant colour only, e.g. 'white','light blue','brown'), "
                    "fabric (or null), pattern (e.g. 'Printed','Embroidered','Floral', or null), "
                    "fit (e.g. 'Straight','Bodycon', or null), gender ('Men'/'Women'/'Unisex'), "
                    "keywords (distinctive searchable words the shopper used that a marketplace "
                    "search understands, e.g. 'japanese text', 'anime', 'colourblock', or null). "
                    "Graphic/print like 'japanese text written on it' => pattern 'Printed' AND keywords 'japanese text'. "
                    "Do NOT invent items not mentioned.\n\nRequest: " + text
                )
                resp = await vlm_chat(
                    client,
                    model=get_vlm_model(),
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"},
                    timeout=20,
                )
                data = json.loads(resp.choices[0].message.content)
                items = [ClothingItem(**{**it, "bounding_box": None}) for it in data.get("items", [])]
                if items:
                    for idx, it in enumerate(items):
                        it.id = idx + 1
                    return OutfitAnalysis(items=merge_coordinated_sets(items))
            except Exception as e:
                log.warning(f"VisionTool: VLM text decomposition failed ({e}); using local parser.")

        items = decompose_text_local(text)
        if items:
            items = merge_coordinated_sets(items)
            for idx, it in enumerate(items):
                it.id = idx + 1
        return OutfitAnalysis(items=items)

    async def local_fallback(self, file_bytes: bytes) -> OutfitAnalysis:
        """VLM-free decomposition: derive items directly from FASHN masks
        (category from label, color from dominant RGB). Coarse attributes, but
        zero API calls. Returns empty analysis if the parser is unavailable."""
        try:
            from app.tools.vision.segmentation import OutfitSegmentation
            seg = OutfitSegmentation(file_bytes)
            if await seg.parse():
                items = seg.derive_items()
                if items:
                    items = merge_coordinated_sets(items)
                    for idx, item in enumerate(items):
                        item.id = idx + 1
                    log.info(f"VisionTool: local FASHN decomposition produced {len(items)} item(s).")
                    return OutfitAnalysis(items=items)
        except Exception as e:
            log.error(f"VisionTool: local fallback failed ({e}).")
        return OutfitAnalysis(items=[])
