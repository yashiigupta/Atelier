"""
Visual catalog index admin API.

- GET  /api/index/status  -> manifest (count, model, backend, built_at) + enabled
- POST /api/index/refresh -> kicks off an incremental crawl+embed in the
                             background (append mode), then hot-reloads the
                             in-memory source so new products are searchable
                             without restarting the server.

For a scheduled/background refresh on a server, cron the script instead:
    */360 * * * *  cd <repo> && ./venv/bin/python backend/scripts/build_index.py --append
"""

import asyncio
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import JSONResponse

from app.core.security import require_admin
from app.tools.search.visual.catalog_index import CatalogIndex
from app.tools.search.visual import index_source

router = APIRouter(prefix="/index", tags=["Index"])

_REFRESH_STATE = {"running": False, "last_result": None}


@router.get("/status")
def status():
    man = CatalogIndex.manifest(index_source.DEFAULT_INDEX_DIR)
    return {
        "built": man is not None,
        "manifest": man,
        "enabled": index_source.get_default_source() is not None,
        "refresh": _REFRESH_STATE,
        "index_dir": index_source.DEFAULT_INDEX_DIR,
    }


async def _run_refresh(marketplaces, queries_file, max_per_query):
    _REFRESH_STATE["running"] = True
    try:
        # Imported lazily so the app doesn't hard-depend on the script module.
        from scripts.build_index import build_or_refresh, DEFAULT_QUERIES
        queries = DEFAULT_QUERIES
        if queries_file:
            with open(queries_file) as f:
                queries = [ln.strip() for ln in f if ln.strip()]
        result = await build_or_refresh(
            marketplaces=marketplaces, queries=queries,
            max_per_query=max_per_query, append=True,
        )
        # Hot-reload the source so the new products are immediately searchable
        index_source.reset_default_source()
        _REFRESH_STATE["last_result"] = result
    except Exception as e:
        _REFRESH_STATE["last_result"] = {"status": "error", "error": str(e)}
    finally:
        _REFRESH_STATE["running"] = False


MAX_PER_QUERY_CAP = 200
KNOWN_MARKETPLACES = {"myntra", "amazon", "flipkart", "ajio", "meesho", "savana"}


@router.post("/refresh", dependencies=[Depends(require_admin)])
async def refresh(background_tasks: BackgroundTasks,
                  marketplaces: str = "myntra,amazon",
                  max_per_query: int = 45):
    # Gated: this crawls live marketplaces. `max_per_query` was unbounded, so a
    # caller could pass 100000 and have the server crawl indefinitely.
    if _REFRESH_STATE["running"]:
        return JSONResponse({"status": "already_running"}, status_code=409)
    if not 1 <= max_per_query <= MAX_PER_QUERY_CAP:
        raise HTTPException(
            status_code=422,
            detail=f"max_per_query must be between 1 and {MAX_PER_QUERY_CAP}.")
    mkts = [m.strip().lower() for m in marketplaces.split(",") if m.strip()]
    unknown = [m for m in mkts if m not in KNOWN_MARKETPLACES]
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown marketplace(s): {', '.join(unknown)}. "
                   f"Known: {', '.join(sorted(KNOWN_MARKETPLACES))}.")
    if not mkts:
        raise HTTPException(status_code=422, detail="No marketplaces specified.")
    background_tasks.add_task(_run_refresh, mkts, None, max_per_query)
    return {"status": "started", "marketplaces": mkts,
            "message": "Incremental index refresh started; poll GET /api/index/status."}
