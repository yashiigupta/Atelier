"""
Local visual embedding ranker — the Google-Lens-style retrieval core.

Embeds the query crop and every candidate product photo, then ranks by cosine
similarity. This scores ALL candidates from ALL marketplaces in well under a
second on CPU/MPS/GPU, so a visually perfect product can never be eliminated by
weak title text before the visual stage.

Model priority (best fashion retrieval first):
1. Marqo-FashionSigLIP — a SigLIP backbone fine-tuned for e-commerce fashion
   with Generalised Contrastive Learning; reported ~+57% over FashionCLIP on
   fashion retrieval benchmarks. This is the primary model.
2. FashionCLIP (patrickjohncyh) — previous default, kept as fallback.
3. OpenAI CLIP ViT-B/32 — generic fallback.
4. None — caller keeps its non-embedding (text) path if torch/transformers
   are unavailable.

Design:
- Lazy singleton: the model loads once on first use (first call downloads the
  weights to the HF cache).
- Inference runs in a thread executor so the async event loop never blocks.
- IMPORTANT: the cosine->score calibration in clip_calibration.json is
  MODEL-SPECIFIC. It is applied only when its stamped model id matches the
  active model; otherwise we use linear defaults and log a warning until it is
  re-fit with benchmark/calibrate_clip.py.
"""

import asyncio
import io
import json
import math
import os
from typing import List, Optional

from app.core.logging_config import get_logger

log = get_logger(__name__)

_MODEL = None
_PROCESSOR = None
_DEVICE = "cpu"
_LOAD_FAILED = False
_ACTIVE_MODEL_ID = None  # set once a model successfully loads

MARQO_FASHION_ID = "Marqo/marqo-fashionSigLIP"
FASHION_CLIP_ID = "patrickjohncyh/fashion-clip"
FALLBACK_CLIP_ID = "openai/clip-vit-base-patch32"

# Load order. FashionCLIP is FIRST on purpose, even though Marqo-FashionSigLIP
# reports stronger fashion retrieval: FashionCLIP is the only model we hold a
# fitted cosine->score calibration for. Leading with Marqo meant the calibration
# was correctly rejected as model-mismatched and every visual score silently came
# from the crude linear fallback instead — trading a measured mapping for an
# unmeasured one to gain an unmeasured retrieval improvement.
#
# To evaluate Marqo properly: set FSA_EMBEDDING_MODEL, re-fit with
# benchmark/calibrate_clip.py, then A/B the two on a labelled query set. Until
# that comparison exists, defaulting to the calibrated model is the defensible
# choice.
DEFAULT_MODEL_PRIORITY = (FASHION_CLIP_ID, MARQO_FASHION_ID, FALLBACK_CLIP_ID)


def _model_priority():
    """Models to try, in order. FSA_EMBEDDING_MODEL pins a specific one to the
    front so the choice is explicit and recorded in benchmark provenance."""
    pinned = (os.environ.get("FSA_EMBEDDING_MODEL") or "").strip()
    if not pinned:
        return DEFAULT_MODEL_PRIORITY
    rest = tuple(m for m in DEFAULT_MODEL_PRIORITY if m != pinned)
    return (pinned,) + rest

# Fallback linear calibration (used only when no fitted calibration exists).
SIM_FLOOR = 0.50
SIM_CEIL = 0.92

# Fitted calibration produced by benchmark/calibrate_clip.py from REAL
# (query crop, correct product) positive pairs and hard negatives.
# Format: {"type": "logistic", "a": ..., "b": ...} -> score = sigmoid(a*cos + b)
CALIBRATION_PATH = os.path.join(os.path.dirname(__file__), "clip_calibration.json")
_CALIBRATION = None
_CALIBRATION_LOADED = False


def _load_calibration():
    global _CALIBRATION, _CALIBRATION_LOADED
    if _CALIBRATION_LOADED:
        return
    # Resolve the active model FIRST. This function compares against
    # _ACTIVE_MODEL_ID and then latches _CALIBRATION_LOADED, so if it ever ran
    # before a model had loaded it would compare against None, reject the
    # calibration, and cache that rejection for the life of the process. Any
    # single early calibrate() call was enough to poison scoring permanently.
    _load_model()
    _CALIBRATION_LOADED = True
    try:
        if os.path.exists(CALIBRATION_PATH):
            with open(CALIBRATION_PATH) as f:
                cal = json.load(f)
            # Calibration is model-specific. Only trust it if it was fit for the
            # active model. An untagged (legacy) file is treated as a mismatch.
            cal_model = cal.get("model")
            if cal_model and _ACTIVE_MODEL_ID and cal_model == _ACTIVE_MODEL_ID:
                _CALIBRATION = cal
                note = ""
                if cal.get("model_provenance", "").startswith("INFERRED"):
                    note = " (model stamp is INFERRED, not recorded at fit time — re-fit to confirm)"
                log.info(f"EmbeddingRanker: loaded fitted calibration for {cal_model}{note}")
            else:
                _CALIBRATION = None
                # Loud, and says exactly what to do about it. This branch used to
                # be the normal path — the calibration file carried no model
                # field, so it was rejected on every single load and all visual
                # scores came from the linear fallback. The only trace was this
                # line on stdout.
                log.warning(
                    f"EmbeddingRanker: WARNING — no usable visual calibration. "
                    f"{os.path.basename(CALIBRATION_PATH)} was fit for '{cal_model}' but the "
                    f"active model is '{_ACTIVE_MODEL_ID}', so cosines are being mapped by the "
                    f"crude linear default ({SIM_FLOOR}..{SIM_CEIL}) instead of a fitted curve. "
                    f"Either set FSA_EMBEDDING_MODEL={cal_model} or re-fit with "
                    f"benchmark/calibrate_clip.py."
                )
    except Exception as e:
        log.warning(f"EmbeddingRanker: failed to load calibration ({e}); using linear defaults")
        _CALIBRATION = None


def calibrate(cos: float) -> float:
    """Maps a raw cosine similarity to a 0..1 visual score. Uses the fitted
    logistic (P(same garment | cosine)) when a model-matched calibration
    exists, else a linear default."""
    _load_calibration()
    if _CALIBRATION and _CALIBRATION.get("type") == "logistic":
        a = float(_CALIBRATION["a"])
        b = float(_CALIBRATION["b"])
        return 1.0 / (1.0 + math.exp(-(a * cos + b)))
    return max(0.0, min(1.0, (cos - SIM_FLOOR) / (SIM_CEIL - SIM_FLOOR)))


def active_model_id() -> Optional[str]:
    """The model id that actually loaded (for calibration stamping / logging)."""
    _load_model()
    return _ACTIVE_MODEL_ID


def calibration_status() -> str:
    """Which cosine->score mapping is ACTUALLY in force, for provenance.

    Reported in benchmark results because the difference is material and was
    previously invisible: a calibration file that fails the model-match guard is
    silently replaced by the crude linear default, and the only trace is one
    line on stdout. If this says "linear-default" while a fitted file exists on
    disk, the fitted logistic is not being used."""
    _load_model()
    _load_calibration()
    if _CALIBRATION and _CALIBRATION.get("type") == "logistic":
        return (f"fitted-logistic(a={_CALIBRATION['a']:.4g},b={_CALIBRATION['b']:.4g}) "
                f"for {_CALIBRATION.get('model')}")
    reason = "no calibration file"
    if os.path.exists(CALIBRATION_PATH):
        try:
            with open(CALIBRATION_PATH) as f:
                stamped = json.load(f).get("model")
            reason = (f"file on disk is stamped for '{stamped}' but active model is "
                      f"'{_ACTIVE_MODEL_ID}' — fitted logistic REJECTED")
        except Exception as e:
            reason = f"calibration file unreadable ({e})"
    return f"linear-default(floor={SIM_FLOOR},ceil={SIM_CEIL}) — {reason}"


def _try_load(model_id: str):
    """Attempt to load a model+processor. Marqo-FashionSigLIP ships custom code,
    so it needs AutoModel/AutoProcessor(trust_remote_code=True); the CLIP models
    load via CLIPModel/CLIPProcessor. Returns (model, processor) or raises."""
    from transformers import AutoModel, AutoProcessor, CLIPModel, CLIPProcessor

    if model_id == MARQO_FASHION_ID:
        model = AutoModel.from_pretrained(model_id, trust_remote_code=True)
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    else:
        model = CLIPModel.from_pretrained(model_id)
        processor = CLIPProcessor.from_pretrained(model_id)
    return model, processor


def _load_model():
    global _MODEL, _PROCESSOR, _DEVICE, _LOAD_FAILED, _ACTIVE_MODEL_ID
    if _MODEL is not None or _LOAD_FAILED:
        return
    try:
        import torch

        # Try each model in priority order; the first that loads wins.
        for model_id in _model_priority():
            try:
                _MODEL, _PROCESSOR = _try_load(model_id)
                _ACTIVE_MODEL_ID = model_id
                break
            except Exception as e:
                log.warning(f"EmbeddingRanker: could not load {model_id} ({e}); trying next.")
                _MODEL, _PROCESSOR = None, None

        if _MODEL is None:
            raise RuntimeError("no embedding model could be loaded")

        if torch.backends.mps.is_available():
            _DEVICE = "mps"
        elif torch.cuda.is_available():
            _DEVICE = "cuda"
        _MODEL = _MODEL.to(_DEVICE).eval()
        log.info(f"EmbeddingRanker: loaded {_ACTIVE_MODEL_ID} on {_DEVICE}")
    except Exception as e:
        log.error(f"EmbeddingRanker: disabled (torch/transformers not usable): {e}")
        _LOAD_FAILED = True


def is_available() -> bool:
    _load_model()
    return _MODEL is not None


def _embed_images_sync(images_bytes: List[bytes]):
    """Returns L2-normalized embeddings for a list of image byte strings.
    Entries that fail to decode produce None rows."""
    import torch
    from PIL import Image

    pil_images = []
    valid_idx = []
    for i, b in enumerate(images_bytes):
        try:
            img = Image.open(io.BytesIO(b))
            if img.mode != "RGB":
                img = img.convert("RGB")
            pil_images.append(img)
            valid_idx.append(i)
        except Exception:
            continue

    embeddings: List[Optional["torch.Tensor"]] = [None] * len(images_bytes)
    if not pil_images:
        return embeddings

    try:
        with torch.no_grad():
            inputs = _PROCESSOR(images=pil_images, return_tensors="pt").to(_DEVICE)
            feats = _MODEL.get_image_features(**inputs)
            # Some models / transformers versions return an output object
            if not torch.is_tensor(feats):
                if getattr(feats, "image_embeds", None) is not None:
                    feats = feats.image_embeds
                elif getattr(feats, "pooler_output", None) is not None:
                    feats = feats.pooler_output
                else:
                    feats = feats[0]
            feats = feats / feats.norm(dim=-1, keepdim=True)
            feats = feats.cpu()
    except Exception as e:
        # Never let an embedding-call quirk (e.g. a model whose get_image_features
        # signature differs) crash a worker — degrade to no embeddings so the
        # caller falls back to its text visual estimate.
        log.warning(f"EmbeddingRanker: image embedding failed ({e}); returning no embeddings.")
        return embeddings

    for row, i in enumerate(valid_idx):
        embeddings[i] = feats[row]
    return embeddings


def _score_sync(crop_bytes: bytes, candidate_bytes: List[Optional[bytes]], raw: bool = False) -> List[Optional[float]]:
    _load_model()
    if _MODEL is None:
        return [None] * len(candidate_bytes)

    # Embed crop + all valid candidates in one batch
    all_bytes = [crop_bytes] + [b if b else b"" for b in candidate_bytes]
    embs = _embed_images_sync(all_bytes)
    crop_emb = embs[0]
    if crop_emb is None:
        return [None] * len(candidate_bytes)

    scores: List[Optional[float]] = []
    for emb in embs[1:]:
        if emb is None:
            scores.append(None)
            continue
        cos = float((crop_emb * emb).sum())
        scores.append(cos if raw else calibrate(cos))
    return scores


# Text->image cosines live in a lower/narrower band than image->image, so they
# get their own linear map. (Ordering is what drives ranking; this just puts the
# scores on a sensible 0..1 scale for FARS.)
TXT_SIM_FLOOR = 0.12
TXT_SIM_CEIL = 0.30


def calibrate_text(cos: float) -> float:
    return max(0.0, min(1.0, (cos - TXT_SIM_FLOOR) / (TXT_SIM_CEIL - TXT_SIM_FLOOR)))


def _embed_text_sync(text: str):
    """L2-normalized embedding of a text query, or None."""
    _load_model()
    if _MODEL is None:
        return None
    import torch
    try:
        with torch.no_grad():
            inputs = _PROCESSOR(text=[text], return_tensors="pt",
                                padding="max_length", truncation=True, max_length=64).to(_DEVICE)
            feats = _MODEL.get_text_features(**inputs)
            if not torch.is_tensor(feats):
                if getattr(feats, "text_embeds", None) is not None:
                    feats = feats.text_embeds
                elif getattr(feats, "pooler_output", None) is not None:
                    feats = feats.pooler_output
                else:
                    feats = feats[0]
            feats = feats / feats.norm(dim=-1, keepdim=True)
            return feats[0].cpu()
    except Exception as e:
        log.warning(f"EmbeddingRanker: text embedding failed ({e}).")
        return None


def _score_text_sync(query_text: str, candidate_bytes: List[Optional[bytes]]) -> List[Optional[float]]:
    _load_model()
    if _MODEL is None:
        return [None] * len(candidate_bytes)
    tvec = _embed_text_sync(query_text)
    if tvec is None:
        return [None] * len(candidate_bytes)
    embs = _embed_images_sync([b if b else b"" for b in candidate_bytes])
    scores: List[Optional[float]] = []
    for emb in embs:
        if emb is None:
            scores.append(None)
            continue
        cos = float((tvec * emb).sum())
        scores.append(calibrate_text(cos))
    return scores


async def score_candidates_by_text(query_text: str, candidate_bytes: List[Optional[bytes]]) -> List[Optional[float]]:
    """Rank candidate product PHOTOS by how well they match a natural-language
    query (text->image similarity). This is the ranking signal for text-only
    searches, where there is no query crop to compare against."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _score_text_sync, query_text, candidate_bytes)


async def score_candidates(crop_bytes: bytes, candidate_bytes: List[Optional[bytes]]) -> List[Optional[float]]:
    """Async wrapper: visual similarity score (0..1) for each candidate image
    against the query crop. None for candidates whose image is missing/broken
    or if the embedding model is unavailable."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _score_sync, crop_bytes, candidate_bytes)


async def raw_cosines(crop_bytes: bytes, candidate_bytes: List[Optional[bytes]]) -> List[Optional[float]]:
    """Uncalibrated cosine similarities — used by the calibration fitter."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _score_sync, crop_bytes, candidate_bytes, True)


def _embed_vectors_sync(images_bytes: List[bytes]):
    """Returns a list of raw L2-normalized embedding vectors (python lists) or
    None per image. Used to build and query the catalog vector index."""
    _load_model()
    if _MODEL is None:
        return [None] * len(images_bytes)
    embs = _embed_images_sync(images_bytes)
    out = []
    for e in embs:
        out.append(None if e is None else [float(x) for x in e.tolist()])
    return out


async def embed_images(images_bytes: List[bytes]) -> List[Optional[List[float]]]:
    """Async: raw normalized embedding vectors for a batch of image bytes.
    Vector dimension matches the active model; entries are None for images that
    fail to decode or when no model is available."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _embed_vectors_sync, images_bytes)


async def embed_image(image_bytes: bytes) -> Optional[List[float]]:
    """Async: raw normalized embedding vector for a single image (or None)."""
    vecs = await embed_images([image_bytes])
    return vecs[0] if vecs else None


def embedding_dim() -> Optional[int]:
    """Dimension of the active model's image embedding, or None if unavailable."""
    _load_model()
    if _MODEL is None:
        return None
    try:
        # Cheap 1x1 probe through the real path so we report the true dim.
        import numpy as np
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (8, 8), (127, 127, 127)).save(buf, format="JPEG")
        vecs = _embed_vectors_sync([buf.getvalue()])
        return len(vecs[0]) if vecs and vecs[0] is not None else None
    except Exception:
        return None


async def warmup():
    """Optionally call at startup so the first user query doesn't pay the
    model load (and possible weight download) cost."""
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _load_model)
