from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.core.logging_config import get_logger
from app.core.security import read_image_upload
from app.tools.vision.vision_tool import VisionTool

log = get_logger(__name__)

router = APIRouter(
    prefix="/vision",
    tags=["Vision"]
)

vision_tool = VisionTool()

# Free-text decomposition goes to the VLM, so an unbounded string is an unbounded
# prompt. No real request needs more than this.
MAX_TEXT_LEN = 2000


@router.get("/")
def health_check():
    return {
        "message": "Vision API Working!"
    }


@router.get("/capabilities")
def capabilities():
    """What is actually configured right now.

    Exists because the UI made several claims the backend could not support —
    naming a specific VLM regardless of configuration, and advertising a catalog
    index that has never been built. Anything the UI asserts about capability
    should be derived from here, not hardcoded in markup."""
    from app.core.config import get_openai_client, get_vlm_model
    from app.tools.ranking import embedding_ranker
    from app.tools.vision import segmentation
    from app.tools.search.visual import index_source

    return {
        "vlm": {
            "configured": get_openai_client() is not None,
            "model": get_vlm_model() if get_openai_client() else None,
        },
        "embedding_model": embedding_ranker.active_model_id(),
        "visual_calibration": embedding_ranker.calibration_status(),
        "garment_segmentation": segmentation.is_available(),
        "catalog_index": index_source.get_default_source() is not None,
    }


@router.post("/analyze")
async def analyze_image(
    image: UploadFile = File(...),
    hint: Optional[str] = Form(None)
):
    # Validated in one place (size / type / decoded format / pixel count) and
    # passed on as bytes. This endpoint previously had no limits and no error
    # handling at all, so any failure surfaced as a bare 500.
    image_bytes = await read_image_upload(image)
    if image_bytes is None:
        raise HTTPException(status_code=400, detail="No image was uploaded.")
    if hint and len(hint) > MAX_TEXT_LEN:
        raise HTTPException(status_code=422,
                            detail=f"hint exceeds {MAX_TEXT_LEN} characters.")
    try:
        return await vision_tool.analyze_image(image_bytes, hint=hint)
    except Exception as e:
        log.error(f"Vision analyze failed: {e}")
        raise HTTPException(status_code=502,
                            detail="Outfit decomposition failed. See server logs.")


@router.post("/decompose_text")
async def decompose_text(text: str = Form(...)):
    """Break a free-text request into independent clothing items (no image)."""
    if not text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty.")
    if len(text) > MAX_TEXT_LEN:
        raise HTTPException(status_code=422,
                            detail=f"text exceeds {MAX_TEXT_LEN} characters.")
    try:
        return await vision_tool.decompose_text(text)
    except Exception as e:
        log.error(f"Text decomposition failed: {e}")
        raise HTTPException(status_code=502,
                            detail="Text decomposition failed. See server logs.")
