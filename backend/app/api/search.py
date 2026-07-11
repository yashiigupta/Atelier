import asyncio
import json
import os
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse

from app.core.logging_config import get_logger
from app.core.security import (acquire_search_slot, check_search_rate,
                               read_image_upload, release_search_slot)
from app.planner.planner import RetrievalPlanner

log = get_logger(__name__)

router = APIRouter(
    prefix="/search",
    tags=["Search"]
)

# Wall-clock cap for one search. Observed mean was 129.9s against a documented
# 10s target, with no upper bound at all: a worker can run nine query rounds x
# six marketplaces x ~120 image downloads plus VLM calls, and only the individual
# HTTP calls had timeouts.
DEFAULT_DEADLINE_S = 120.0


def _deadline() -> float:
    try:
        return max(10.0, float(os.environ.get("FSA_SEARCH_DEADLINE_S", DEFAULT_DEADLINE_S)))
    except (TypeError, ValueError):
        return DEFAULT_DEADLINE_S


@router.post("/stream")
async def stream_search(
    request: Request,
    image: Optional[UploadFile] = File(None),
    threshold: float = Form(0.90),
    items: Optional[str] = Form(None),
    hint: Optional[str] = Form(None),
    results_per_item: int = Form(3),
    strategy: Optional[str] = Form(None),
):
    # Validate the numeric knobs. `threshold` is compared directly against a FARS
    # score, so a value outside (0, 1] either early-stops instantly or never stops.
    if not 0.0 < threshold <= 1.0:
        raise HTTPException(status_code=422, detail="threshold must be in (0.0, 1.0].")
    if not 1 <= results_per_item <= 5:
        raise HTTPException(status_code=422, detail="results_per_item must be 1-5.")
    if strategy and strategy.lower() not in ("ladder", "agent"):
        raise HTTPException(status_code=422,
                            detail="strategy must be 'ladder' or 'agent'.")

    # Throttle BEFORE doing any work. This endpoint had no auth and no rate limit
    # while the cheaper admin endpoints were gated — an inversion that became a
    # real exposure once the agent policy (up to ~45 LLM calls per request) was
    # selectable from the UI. The agent gets a tighter budget than the ladder
    # because it costs an LLM call per step. Loopback is exempt.
    check_search_rate(request, strategy)

    # Read + validate the upload ONCE, here: size, declared content type, decoded
    # format and pixel count. Previously there were no limits at all, and the file
    # was read twice (planner for cropping, vision tool for the VLM call).
    image_bytes = await read_image_upload(image)

    items_list = None
    if items:
        try:
            raw_items = json.loads(items)
            from app.schemas.fashion import ClothingItem
            items_list = [ClothingItem(**item) for item in raw_items]
        except Exception as e:
            # Silently ignoring this gave the client a COMPLETELY different search
            # (a full VLM re-decomposition) with a 200 and no explanation.
            log.warning(f"Rejecting malformed items JSON from client: {e}")
            raise HTTPException(
                status_code=422,
                detail=f"`items` must be a JSON array of ClothingItem objects: {e}",
            )

    # Taken here, not inside the generator: raising once the stream has started
    # cannot produce a 503. Released in the generator's finally.
    acquire_search_slot()

    planner = RetrievalPlanner(confidence_threshold=threshold, search_strategy=strategy)
    event_queue = asyncio.Queue()

    # Polled by the planner between stages, so a closed tab actually stops the
    # scraping instead of running to completion for nobody.
    disconnected = {"value": False}

    async def event_generator():
        task = asyncio.create_task(planner.execute_search(
            image_bytes, event_queue, items=items_list, hint=hint,
            results_per_item=results_per_item,
            deadline_s=_deadline(),
            is_cancelled=lambda: disconnected["value"],
        ))

        try:
            while not task.done() or not event_queue.empty():
                try:
                    event = await asyncio.wait_for(event_queue.get(), timeout=1.0)
                    yield f"data: {json.dumps(event)}\n\n"
                    event_queue.task_done()
                except asyncio.TimeoutError:
                    # The heartbeat keeps the connection alive and is also where
                    # we notice the client has gone away.
                    if await request.is_disconnected():
                        disconnected["value"] = True
                        log.info("Client disconnected mid-search; cancelling the run.")
                        task.cancel()
                        break
                    yield ": heartbeat\n\n"

            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as e:
                # Log the detail, don't ship the raw exception text to the client.
                log.error(f"Search execution failed: {e}")
                payload = {"event": "error",
                           "data": {"message": "Search failed. See server logs for details."}}
                yield f"data: {json.dumps(payload)}\n\n"
        finally:
            # Covers the generator being closed without hitting the break above.
            if not task.done():
                disconnected["value"] = True
                task.cancel()
            release_search_slot()

    return StreamingResponse(
        event_generator(),
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        },
        media_type="text/event-stream"
    )
