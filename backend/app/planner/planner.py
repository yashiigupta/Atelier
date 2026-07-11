import asyncio
import base64
import io
import time
from PIL import Image
from typing import Callable, List, Dict, Any, Optional
from app.schemas.fashion import OutfitAnalysis, ClothingItem, ProductMatch
from app.tools.vision.vision_tool import VisionTool
from app.tools.vision.segmentation import OutfitSegmentation
from app.planner.worker import RetrievalWorker
from app.tools.ranking.fars import parse_price_constraint
from app.core.timing import SpanRecorder
from app.core.vlm_breaker import get_vlm_breaker

from app.core.logging_config import get_logger

log = get_logger(__name__)

# Share of the remaining search deadline a worker may spend on RETRIEVAL. The
# rest covers what happens after: the winner's VLM explanation, diverse-option
# selection and serialisation. 0.75 leaves ~30s of a 120s search for those.
RETRIEVAL_BUDGET_FRACTION = 0.75

class RetrievalPlanner:
    def __init__(self, confidence_threshold: float = 0.90,
                 search_strategy: str = None):
        self.vision_tool = VisionTool()
        self.confidence_threshold = confidence_threshold
        # Retrieval policy: "ladder" (deterministic baseline) or "agent"
        # (model-driven tool calling, falling back to the ladder). Env default so
        # the A/B can be flipped without a code change.
        import os
        self.search_strategy = (
            search_strategy or os.environ.get("FSA_SEARCH_STRATEGY") or "ladder"
        ).lower()

    @staticmethod
    def _describe_budget(pc: dict) -> str:
        if pc.get("target") is not None:
            return f"around ₹{int(pc['target'])}"
        lo, hi = pc.get("min"), pc.get("max")
        if lo is not None and hi is not None:
            return f"₹{int(lo)}–₹{int(hi)}"
        if hi is not None:
            return f"{'below' if pc.get('exclusive_max') else 'up to'} ₹{int(hi)}"
        if lo is not None:
            return f"above ₹{int(lo)}"
        return "any price"

    async def execute_search(
        self,
        file_bytes: Optional[bytes],
        event_queue: asyncio.Queue,
        items: Optional[List[ClothingItem]] = None,
        hint: Optional[str] = None,
        results_per_item: int = 3,
        deadline_s: Optional[float] = None,
        is_cancelled: Optional[Callable[[], bool]] = None,
    ):
        """Runs the retrieval pipeline, pushing progress events onto event_queue.

        Takes already-read, already-validated image BYTES (None for a text-only
        search). Previously took the UploadFile and read it here while
        VisionTool.analyze_image read the same file again, so each request
        buffered the upload twice with no single point to enforce limits.

        deadline_s caps total wall-clock for the whole search; is_cancelled is
        polled so a disconnected client stops the work instead of leaving it to
        burn scraper requests and VLM tokens.
        """
        started_at = time.monotonic()

        # ONE recorder for the whole search, shared with every worker, so the
        # stage breakdown describes the request the user waited on rather than
        # per-garment fragments that cannot be added together.
        spans = SpanRecorder()

        def cancelled() -> bool:
            """True once the client has gone away. Checked at the boundaries
            between expensive stages: previously nothing terminated a wedged
            search, so closing the browser tab left decomposition, six scrapers
            and the VLM calls running to completion for nobody."""
            try:
                return bool(is_cancelled and is_cancelled())
            except Exception:
                return False

        # Parse a budget from the hint once (applies to all workers).
        price_constraint = parse_price_constraint(hint)
        if price_constraint:
            await event_queue.put({
                "event": "decomposing",
                "data": {"message": f"Budget detected from your description: {self._describe_budget(price_constraint)} 💰"}
            })

        if items is not None:
            await event_queue.put({
                "event": "decomposing",
                "data": {"message": "Using user-verified clothing components... 📝"}
            })
            analysis = OutfitAnalysis(items=items)
        else:
            # Step 1: Decomposition.
            # Report the model that is ACTUALLY configured. This said "using
            # Gemini 2.5 Flash" unconditionally, which was wrong two ways: the
            # provider is swappable via VLM_MODEL/VLM_BASE_URL, and with no key
            # configured there is no VLM in the loop at all — vision_tool falls
            # back to local-only decomposition.
            from app.core.config import get_openai_client, get_vlm_model
            if get_openai_client():
                detail = f"using {get_vlm_model()}"
            else:
                detail = "using the local garment parser (no vision model configured)"

            if file_bytes is not None:
                await event_queue.put({
                    "event": "decomposing",
                    "data": {"message": f"Reading outfit details and decomposing items {detail}... 👁️"}
                })
                with spans.span("decompose", items=1):
                    analysis: OutfitAnalysis = await self.vision_tool.analyze_image(
                        file_bytes, hint=hint)
            elif (hint or "").strip():
                # TEXT-ONLY request: no image to analyse, so decompose the words.
                # This branch was missing entirely — analyze_image(None) was called
                # and crashed on Image.open(BytesIO(None)), so POSTing just a
                # `hint` to /api/search/stream returned a 500. The UI never hit it
                # because it calls /api/vision/decompose_text first and sends
                # `items`, but anyone driving the documented endpoint directly
                # (including from /docs) got an error.
                await event_queue.put({
                    "event": "decomposing",
                    "data": {"message": f"Reading your description and picking out the pieces {detail}... 📝"}
                })
                with spans.span("decompose", items=1):
                    analysis = await self.vision_tool.decompose_text(hint)
            else:
                # Nothing to work from at all.
                await event_queue.put({
                    "event": "error",
                    "data": {"message": "Send an image, a description, or the items to search for."}
                })
                await event_queue.put({
                    "event": "finished",
                    "data": {"items": [], "matches": {}, "partial": False,
                             "message": "Nothing to search for."}
                })
                return

            if not analysis.items:
                await event_queue.put({
                    "event": "error",
                    "data": {"message": "I couldn't identify any clothing items to search for."}
                })
                await event_queue.put({
                    "event": "finished",
                    "data": {"items": [], "matches": {}, "partial": False,
                             "message": "No items identified."}
                })
                return
            
            await event_queue.put({
                "event": "decomposition_complete",
                "data": {
                    "message": f"Successfully decomposed outfit into {len(analysis.items)} items.",
                    "items": [item.model_dump() for item in analysis.items]
                }
            })
        
        # Load original image in PIL for cropping (skip entirely for text-only).
        pil_img = None
        if file_bytes is not None:
            try:
                pil_img = Image.open(io.BytesIO(file_bytes))
                if pil_img.mode != "RGB":
                    pil_img = pil_img.convert("RGB")
            except Exception as e:
                log.warning(f"Planner: failed to open uploaded image for cropping: {e}")

        # Hybrid decomposition: FASHN pixel-level parsing for WHERE each
        # garment is (background-free crops); the VLM already answered WHAT.
        segmentation = None
        try:
            if file_bytes is not None:
                segmentation = OutfitSegmentation(file_bytes)
                with spans.span("segment", items=1):
                    parsed = await segmentation.parse()
                if parsed:
                    await event_queue.put({
                        "event": "decomposing",
                        "data": {"message": "Garment segmentation complete (FASHN human parser) — extracting background-free crops. ✂️"}
                    })
                else:
                    segmentation = None
        except Exception as e:
            log.warning(f"Planner: segmentation unavailable, falling back to bbox crops: {e}")
            segmentation = None
            
        # Step 2: Prepare Workers
        workers: List[RetrievalWorker] = []
        
        # Define callback to pipe worker log events to our SSE queue.
        # Workers run on the same event loop, so put_nowait is safe here.
        def make_callback(item_id: int):
            def callback(event_data: Dict[str, Any]):
                event_queue.put_nowait({
                    "event": "worker_update",
                    "data": event_data
                })
            return callback

        # Crop each item and build its retrieval task
        for item in analysis.items:
            crop_bytes = None

            # Preferred: garment-masked crop (person/background removed)
            if segmentation:
                try:
                    with spans.span("crop", items=1):
                        crop_bytes = segmentation.crop_for_category(item.category, item.bounding_box)
                    if crop_bytes:
                        log.debug(f"Planner: segmentation crop used for item {item.id} ({item.category})")
                except Exception as e:
                    log.warning(f"Planner: segmentation crop failed for item {item.id}: {e}")

            # Fallback: plain bounding-box crop
            if crop_bytes is None and pil_img and item.bounding_box:
                try:
                    # Bounding box: [ymin, xmin, ymax, xmax]
                    ymin, xmin, ymax, xmax = item.bounding_box
                    w, h = pil_img.size
                    
                    left = xmin * w
                    top = ymin * h
                    right = xmax * w
                    bottom = ymax * h
                    
                    # Ensure coordinates are within bounds
                    left = max(0, min(w, left))
                    top = max(0, min(h, top))
                    right = max(0, min(w, right))
                    bottom = max(0, min(h, bottom))
                    
                    if (right - left) > 5 and (bottom - top) > 5:
                        with spans.span("crop", items=1):
                            cropped = pil_img.crop((left, top, right, bottom))
                            buffered = io.BytesIO()
                            cropped.save(buffered, format="JPEG", quality=85)
                            crop_bytes = buffered.getvalue()
                        log.debug(f"Planner: bbox crop used for item {item.id} ({item.category})")
                except Exception as e:
                    log.warning(f"Planner: bbox crop failed for item {item.id}: {e}")
            
            # One retrieval task per garment (run concurrently below)
            # Retrieval budget derived from what is LEFT of the whole-search
            # deadline, with headroom reserved for the work that happens after
            # retrieval (VLM explanation for the winner, selection, serialisation).
            # Workers run concurrently, so each may use the remaining wall-clock —
            # but it must stop ITSELF before the outer deadline hard-cancels it,
            # since a truncated agent run is worse than a completed ladder run.
            retrieval_budget = None
            if deadline_s and deadline_s > 0:
                remaining = deadline_s - (time.monotonic() - started_at)
                retrieval_budget = max(20.0, remaining * RETRIEVAL_BUDGET_FRACTION)

            worker = RetrievalWorker(
                item_id=item.id,
                query_item=item,
                crop_bytes=crop_bytes,
                confidence_threshold=self.confidence_threshold,
                event_callback=make_callback(item.id),
                price_constraint=price_constraint,
                results_per_item=results_per_item,
                search_strategy=self.search_strategy,
                is_cancelled=is_cancelled,
                retrieval_budget_s=retrieval_budget,
                spans=spans,
            )
            workers.append(worker)
            
            await event_queue.put({
                "event": "worker_spawned",
                "data": {
                    "item_id": item.id,
                    "category": item.category,
                    "message": f"Searching for your {item.category} (item {item.id})"
                }
            })
            
        # Step 3: Run Workers in Parallel
        def worker_crop_data_url(worker: RetrievalWorker) -> Optional[str]:
            """The exact crop this worker searched with, as a data URL. The
            frontend renders THIS as the 'Your item' thumbnail so it can never
            desync from the item the worker actually retrieved (fixes wrong
            crops, e.g. a shoe shown on the jeans card)."""
            if not worker.crop_bytes:
                return None
            try:
                b64 = base64.b64encode(worker.crop_bytes).decode("utf-8")
                return f"data:image/jpeg;base64,{b64}"
            except Exception:
                return None

        async def run_worker(worker: RetrievalWorker) -> Optional[ProductMatch]:
            if cancelled():
                log.info(f"Planner: client gone, skipping worker {worker.item_id}.")
                return None
            try:
                match = await worker.execute()
                worker.final_match = match
                worker.streamed_finish = True
                # Yield worker finished event with the FULL set of varied options
                # (best / budget / design). `match` kept for backward compat.
                await event_queue.put({
                    "event": "worker_finished",
                    "data": {
                        "item_id": worker.item_id,
                        "category": worker.query_item.category,
                        "match": match.model_dump() if match else None,
                        "matches": [m.model_dump() for m in worker.top_results],
                        "query_crop": worker_crop_data_url(worker),
                        # Which retrieval policy ran, and — for the agent — the
                        # actions it chose. Sent so the UI can show its work
                        # instead of presenting identical result cards whichever
                        # policy produced them.
                        "strategy": getattr(worker, "strategy", None),
                        "agent_trace": getattr(worker, "agent_trace", None) or None,
                    }
                })
                return match
            except Exception as e:
                log.error(f"Planner: worker {worker.item_id} failed: {e}")
                worker.streamed_finish = True
                await event_queue.put({
                    "event": "worker_finished",
                    "data": {
                        "item_id": worker.item_id,
                        "category": worker.query_item.category,
                        "match": None,
                        "matches": [],
                        "query_crop": worker_crop_data_url(worker),
                        "error": str(e)
                    }
                })
                return None

        # Step 3: run every garment's retrieval concurrently, under one overall
        # wall-clock cap. Nothing used to bound this: each worker could run up to
        # nine query rounds x six marketplaces x ~120 image downloads plus VLM
        # calls, with only per-request timeouts and no total deadline — which is
        # how the mean search time reached 129.9s against a documented 10s target.
        gather = asyncio.gather(*(run_worker(w) for w in workers))
        timed_out = False
        try:
            if deadline_s and deadline_s > 0:
                remaining = deadline_s - (time.monotonic() - started_at)
                if remaining <= 0:
                    raise asyncio.TimeoutError
                results = await asyncio.wait_for(gather, timeout=remaining)
            else:
                results = await gather
        except asyncio.TimeoutError:
            timed_out = True
            gather.cancel()
            try:
                await gather
            except (asyncio.CancelledError, Exception):
                pass
            log.warning(
                f"Planner: search exceeded its {deadline_s}s deadline; salvaging "
                f"best-so-far results for {len(workers)} item(s)."
            )
            await event_queue.put({
                "event": "worker_update",
                "data": {"message": (
                    f"Search hit the {int(deadline_s)}s time limit — returning the best "
                    f"matches found so far. ⏱️")},
            })
            # Salvage: a cancelled worker has already scored every candidate it
            # pooled (_scored_by_url accumulates across rounds), so ranking and
            # selection are pure sync work — only the VLM explanation is
            # skipped. Without this, a timeout discarded EVERY result,
            # including workers that were seconds from finishing.
            for worker in workers:
                if getattr(worker, "streamed_finish", False):
                    continue
                try:
                    best = worker.finalize()
                    if best:
                        best = worker._select_color_aware(worker.ranked_matches) or best
                        best = worker._prefer_presentable(worker.ranked_matches, best)
                        worker.top_results = worker._select_diverse(worker.ranked_matches, best)
                        for m in worker.top_results:
                            m.explanation = m.explanation or worker._honest_fallback(m)
                        best = worker.top_results[0]
                    worker.final_match = best
                    await event_queue.put({
                        "event": "worker_finished",
                        "data": {
                            "item_id": worker.item_id,
                            "category": worker.query_item.category,
                            "match": best.model_dump() if best else None,
                            "matches": [m.model_dump() for m in worker.top_results],
                            "query_crop": worker_crop_data_url(worker),
                            "strategy": getattr(worker, "strategy", None),
                            "partial": True,
                        }
                    })
                except Exception as e:
                    log.error(f"Planner: salvage for worker {worker.item_id} failed: {e}")

        # Per-item results: what each worker returned (or what the salvage
        # recovered). Keyed by item id, not list position, so a worker that
        # never ran simply reports None.
        by_item = {w.item_id: getattr(w, "final_match", None) for w in workers}
        final_matches = {}
        for item in analysis.items:
            final_matches[str(item.id)] = by_item.get(item.id)

        # Where the time went, and what verification cost. Attached to the
        # terminal event so a slow search is diagnosable from a single response
        # instead of needing the run to be reproduced under a profiler.
        verify_cost = {
            "api_calls": sum(w.verify_api_calls for w in workers),
            "cache_hits": sum(w.verify_cache_hits for w in workers),
            "cache_misses": sum(w.verify_cache_misses for w in workers),
            "skipped_breaker": sum(w.verify_skipped_breaker for w in workers),
            # Included so a low-precision result set is self-explaining: without
            # it, a quota-limited search looks indistinguishable from a search
            # where the ranker simply did worse.
            "breaker": get_vlm_breaker().state(),
        }

        await event_queue.put({
            "event": "finished",
            "data": {
                "items": [item.model_dump() for item in analysis.items],
                "matches": {k: (v.model_dump() if v else None) for k, v in final_matches.items()},
                "partial": timed_out,
                "stages": spans.snapshot(),
                "verify_cost": verify_cost,
                "message": ("Search stopped at its time limit — showing what was found. ⏱️"
                            if timed_out else
                            "Retrieval process completed successfully! 🚀")
            }
        })
