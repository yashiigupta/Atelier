import os
import sys
import json
from fastapi import APIRouter, BackgroundTasks, Depends
from fastapi.responses import JSONResponse

from app.core.logging_config import get_logger
from app.core.paths import BENCHMARK_RESULTS_PATH, PROJECT_ROOT
from app.core.security import require_admin

log = get_logger(__name__)

router = APIRouter(
    prefix="/benchmark",
    tags=["Benchmark"]
)

# In-process re-entrancy guard. Single-process only — a multi-worker uvicorn
# deployment needs a real lock, and the same caveat applies to index.py's
# _REFRESH_STATE.
_RUN_STATE = {"running": False}

# The `benchmark` package lives at the repo root, but uvicorn typically runs
# from backend/ (only backend/ on sys.path), so `import benchmark...` fails and
# the "Execute Live Benchmark Run" button 500s. Put the repo root on the path.
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def get_default_results():
    """Returned when no benchmark has been run yet. Numbers are never invented —
    metrics only appear after a real evaluation run."""
    return {
        "status": "not_run",
        "timestamp": None,
        "metrics": {},
        "baselines": {},
        "honesty_notes": [
            "No benchmark has been run yet.",
            "Verified accuracy requires human-labelled known_product_urls in "
            "test_queries.json.",
            "External baselines (Google Lens, marketplace image search) must be "
            "measured manually per benchmark/BENCHMARK.md — no scripted numbers "
            "are claimed.",
        ],
        "per_query": [],
        "details": "Awaiting first honest benchmark run."
    }


def _annotate_staleness(report: dict) -> dict:
    """Flag results that no longer describe the current code.

    Without this, a results file produced eight days before fars.py, worker.py
    and embedding_ranker.py were all rewritten was still served as
    `"status": "success"` and charted on the landing page. The numbers were real
    when produced; they simply stopped describing the shipped pipeline, and
    nothing said so. Staleness is derived, never stored, so it stays correct as
    the code moves underneath a fixed results file."""
    try:
        from app.core.provenance import code_fingerprint
        current = code_fingerprint()
    except Exception as e:
        report["staleness"] = {"state": "unknown", "reason": f"fingerprint failed: {e}"}
        return report

    recorded = (report.get("provenance") or {}).get("code_fingerprint")
    if not recorded:
        report["staleness"] = {
            "state": "unverifiable",
            "current_fingerprint": current,
            "reason": ("This result predates provenance stamping, so it cannot be "
                       "matched to any version of the scoring code. Re-run the "
                       "benchmark before quoting these numbers."),
        }
        report["status"] = "stale"
    elif recorded != current:
        report["staleness"] = {
            "state": "stale",
            "recorded_fingerprint": recorded,
            "current_fingerprint": current,
            "reason": ("The ranking / retrieval code has changed since this run. "
                       "These numbers describe a previous version of the pipeline."),
        }
        report["status"] = "stale"
    else:
        report["staleness"] = {"state": "current", "current_fingerprint": current}
    return report


@router.get("/results")
def get_results():
    if os.path.exists(BENCHMARK_RESULTS_PATH):
        try:
            with open(BENCHMARK_RESULTS_PATH, "r") as f:
                return _annotate_staleness(json.load(f))
        except Exception as e:
            # A corrupt results file used to be reported as "not_run", which is
            # indistinguishable from never having benchmarked. Say what happened.
            log.error(f"Failed to read benchmark results: {e}")
            return {
                **get_default_results(),
                "status": "error",
                "details": f"benchmark/results.json exists but could not be parsed: {e}",
            }

    return get_default_results()


@router.post("/run", dependencies=[Depends(require_admin)])
async def run_benchmark(background_tasks: BackgroundTasks):
    # Gated: this kicks off ~10 queries x up to 130s of live marketplace scraping
    # plus billable VLM calls, and had no auth and no re-entrancy guard at all —
    # so a public deployment was an open, unmetered scraping-and-spend proxy.
    if _RUN_STATE["running"]:
        return JSONResponse(
            {"status": "already_running",
             "message": "A benchmark run is already in progress."},
            status_code=409,
        )

    try:
        from benchmark.benchmark_runner import run_evaluation_suite
    except Exception as e:
        log.error(f"Could not import the benchmark runner: {e}")
        return JSONResponse(
            {"status": "error", "message": f"Could not load benchmark runner: {e}"},
            status_code=500,
        )

    async def _guarded_run():
        _RUN_STATE["running"] = True
        try:
            await run_evaluation_suite()
        except Exception as e:
            log.error(f"Benchmark run failed: {e}")
        finally:
            _RUN_STATE["running"] = False

    background_tasks.add_task(_guarded_run)
    return {
        "status": "started",
        "message": (
            "Live benchmark started in the background. It runs REAL scraping per "
            "query and (if a visual index exists) does two passes (index off/on), "
            "so it can take several minutes. Poll GET /api/benchmark/results."
        ),
    }
