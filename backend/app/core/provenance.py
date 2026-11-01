"""
Provenance stamping for benchmark results.

The problem this solves: `benchmark/results.json` used to record only a
timestamp. Its numbers were produced on 2026-07-09, while `fars.py`,
`worker.py` and `embedding_ranker.py` were all rewritten on 2026-07-17 — so the
published metrics described a scoring pipeline that no longer existed, and
`GET /api/benchmark/results` still served them as `"status": "success"`. Nobody,
including the author, could tell by inspection whether a result matched the code.

So every run now stamps WHICH code produced it:

  code_fingerprint()   cheap — hashes the source files that determine scoring.
                       Used by the API to detect staleness without importing
                       torch or loading a model.
  runtime_provenance() fuller — adds git commit, the embedding model that
                       actually loaded, and whether the fitted calibration was
                       applied. Used by the runner, which has already paid the
                       model-load cost.

A fingerprint mismatch does not mean the numbers were wrong when produced; it
means they no longer describe the current code and must be re-run before being
quoted.
"""

import hashlib
import os
import subprocess
from typing import Any, Dict, Optional

from app.core.paths import APP_DIR as _APP_DIR, PROJECT_ROOT  # noqa: E402

# Source files whose contents change what a benchmark number MEANS. Ranking
# weights, the retrieval loop, the visual scorer and its calibration all qualify;
# the frontend and the API layer do not.
SCORING_SOURCES = (
    os.path.join(_APP_DIR, "tools", "ranking", "fars.py"),
    os.path.join(_APP_DIR, "tools", "ranking", "embedding_ranker.py"),
    os.path.join(_APP_DIR, "tools", "ranking", "clip_calibration.json"),
    os.path.join(_APP_DIR, "planner", "worker.py"),
    os.path.join(_APP_DIR, "planner", "planner.py"),
    # The agent's tool definitions and system prompt decide WHICH QUERIES RUN,
    # so editing them changes what a benchmark number means just as surely as
    # changing a FARS weight does. Omitting this left a hole in the very
    # mechanism built to catch that: a prompt rewrite would have shifted the
    # results while the fingerprint still reported "current".
    os.path.join(_APP_DIR, "planner", "agent.py"),
    os.path.join(_APP_DIR, "tools", "search", "marketplace_tool.py"),
    os.path.join(_APP_DIR, "tools", "vision", "segmentation.py"),
    # Decides WHETHER A CACHED VERDICT IS REUSED, and a reused verdict is the
    # visual sub-score FARS consumes. A change that loosened the key would let
    # verdicts be served for inputs that did not produce them — silently, and
    # looking exactly like a fast confident score. Same bar as agent.py.
    #
    # Deliberately NOT listed: core/timing.py. It only measures, and it cannot
    # move a score. Folding pure instrumentation into this fingerprint would
    # mark unrelated accuracy results stale every time a span moved, and a
    # staleness signal that cries wolf is one people learn to ignore.
    os.path.join(_APP_DIR, "tools", "vision", "verdict_cache.py"),
    # Decides WHEN VERIFICATION HAPPENS AT ALL. With the breaker open the visual
    # sub-score falls back to a raw embedding cosine instead of a VLM judgement,
    # which moves FARS — so a change to its classification or cooldown changes
    # what a benchmark number means.
    os.path.join(_APP_DIR, "core", "vlm_breaker.py"),
    os.path.join(PROJECT_ROOT, "benchmark", "benchmark_runner.py"),
    os.path.join(PROJECT_ROOT, "benchmark", "test_queries.json"),
    # The real-photo split (Q11-Q25) is run alongside it with
    # FSA_BENCHMARK_SPLITS=all, so its labels move the numbers just the same.
    os.path.join(PROJECT_ROOT, "benchmark", "extended", "test_queries_realworld.json"),
)


def code_fingerprint() -> str:
    """Short, stable hash of the scoring-critical sources.

    Cheap by design: pure file reads, no imports of torch/transformers, so the
    API can call it on every request. A missing file hashes as absent rather
    than raising, because a fingerprint that fails closed is more useful than
    one that 500s."""
    h = hashlib.sha256()
    for path in SCORING_SOURCES:
        rel = os.path.relpath(path, PROJECT_ROOT)
        h.update(rel.encode("utf-8"))
        try:
            with open(path, "rb") as f:
                h.update(f.read())
        except OSError:
            h.update(b"<absent>")
    return h.hexdigest()[:16]


def git_commit() -> Optional[str]:
    """Short HEAD sha, or None if this isn't a git repo / has no commits yet."""
    try:
        out = subprocess.run(
            ["git", "-C", PROJECT_ROOT, "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if out.returncode == 0:
            return out.stdout.strip() or None
    except Exception:
        pass
    return None


def git_dirty() -> Optional[bool]:
    """True if tracked files have uncommitted changes. None if undeterminable.

    Worth recording: a result produced from a dirty tree cannot be reproduced
    from any commit."""
    try:
        out = subprocess.run(
            ["git", "-C", PROJECT_ROOT, "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=5,
        )
        if out.returncode == 0:
            return bool(out.stdout.strip())
    except Exception:
        pass
    return None


def runtime_provenance(confidence_threshold: Optional[float] = None) -> Dict[str, Any]:
    """Full provenance for a benchmark run. Touches the embedding ranker, so
    only call this from a context that has already loaded (or is willing to
    load) the model."""
    prov: Dict[str, Any] = {
        "code_fingerprint": code_fingerprint(),
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "confidence_threshold": confidence_threshold,
        "embedding_model": None,
        "visual_calibration": None,
    }

    try:
        from app.tools.ranking import embedding_ranker
        prov["embedding_model"] = embedding_ranker.active_model_id()
        status = getattr(embedding_ranker, "calibration_status", None)
        if callable(status):
            prov["visual_calibration"] = status()
    except Exception as e:
        prov["embedding_model"] = f"<unavailable: {e}>"

    try:
        from app.core.config import get_vlm_model, get_openai_client
        prov["vlm_model"] = get_vlm_model()
        prov["vlm_configured"] = get_openai_client() is not None
    except Exception:
        prov["vlm_model"] = None
        prov["vlm_configured"] = None

    return prov
