import asyncio
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app import __version__
from app.api import vision, search, benchmark, assistant, index as index_api
from app.core.logging_config import configure_logging, get_logger
from app.core.paths import FRONTEND_DIR
from app.core.security import cors_origins

configure_logging()
log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown. Replaces the deprecated @app.on_event hooks, which
    (together with asyncio.get_event_loop()) printed two DeprecationWarnings on
    every boot — the first thing anyone running this saw."""
    # Load FashionCLIP + the FASHN parser in the background so the first user
    # query doesn't pay the model load (and first-time weight download) cost.
    from app.tools.ranking import embedding_ranker
    from app.tools.vision import segmentation

    async def warm_models():
        """Warm both local models SEQUENTIALLY.

        These used to be two concurrent create_task() calls, and that was a race:
        transformers 5.x initialises its submodules lazily and is not safe against
        two threads first-importing different parts of it at once. The loser threw
            cannot import name 'SegformerForSemanticSegmentation' from 'transformers'
        and segmentation.warmup() swallowed it, so the FASHN parser silently never
        loaded under the server and the planner fell back to plain bounding-box
        crops every time — i.e. the "hybrid decomposition" half of the pipeline was
        dark, with the only trace a line on stdout. Loading the module once here on
        the event loop before either executor runs, then warming in sequence,
        removes the race. Startup is a few seconds slower and still fully
        backgrounded, so no request waits on it.
        """
        try:
            import transformers  # noqa: F401  (single, ordered first import)
        except Exception as e:
            log.error(f"transformers unavailable; local models disabled: {e}")
            return
        await embedding_ranker.warmup()
        await segmentation.warmup()
        log.info("Startup: local model warmup finished "
                 f"(embedding={embedding_ranker.active_model_id()}, "
                 f"segmentation={'ready' if segmentation.is_available() else 'UNAVAILABLE'}).")

    warmups = [asyncio.create_task(warm_models())]
    log.info("Startup: warming local models in the background.")
    try:
        yield
    finally:
        for t in warmups:
            t.cancel()
        # Cleanly close the shared headless-browser crawler if it started.
        from app.tools.search import fetch_engine
        await fetch_engine.shutdown()
        log.info("Shutdown complete.")


app = FastAPI(
    title="Fashion Search Agent",
    description=(
        "Visual fashion search: garment decomposition, parallel multi-marketplace "
        "retrieval, and two-stage visual re-ranking (embedding pool scan + VLM "
        "verification of the top-k)."
    ),
    version=__version__,
    lifespan=lifespan,
)

# CORS. Origins come from FSA_CORS_ORIGINS and default to localhost — NOT "*".
# This was `allow_origins=["*"]` with `allow_credentials=True`, which is a
# flagged anti-pattern and was also the shipped configuration rather than a
# dev-only override, since nothing gated it on the environment.
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Admin-Token"],
)

@app.get("/api/meta")
def meta():
    """Version and marketplace list, read by the frontend instead of hardcoding.

    The UI badge said "v1.0" while FastAPI said "0.1.0", and "6 Indian
    marketplaces" was hardcoded in three places while BENCHMARK.md listed five —
    four hand-maintained facts with no shared source. All of it now derives from
    app.__version__ and worker.MARKETPLACE_NAMES."""
    from app.planner.worker import MARKETPLACE_NAMES
    return {
        "name": "Atelier",
        "version": __version__,
        "marketplaces": list(MARKETPLACE_NAMES),
        "marketplace_count": len(MARKETPLACE_NAMES),
    }


# Include routers
app.include_router(vision.router, prefix="/api")
app.include_router(search.router, prefix="/api")
app.include_router(benchmark.router, prefix="/api")
app.include_router(index_api.router, prefix="/api")
app.include_router(assistant.router, prefix="/api")

# Frontend location comes from app.core.paths (one definition, see that module).

# Mount frontend directory for static assets
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

# Serve index.html at root
@app.get("/")
def read_index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))