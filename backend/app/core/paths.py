"""
Canonical filesystem locations.

Repo-root resolution was hand-rolled in seven places with three different
`..`-depths — `main.py` walked up two, `api/benchmark.py` three,
`visual/index_source.py` five (with a comment explaining the count, because it
was unmaintainable). Two of them also mutated `sys.path` at import time. Moving a
single file broke an unrelated path silently, which is exactly the kind of thing
that makes a repo feel fragile to a new reader.

One definition, derived once, imported everywhere.

    backend/app/core/paths.py
    └── APP_DIR      = backend/app
        BACKEND_DIR  = backend
        PROJECT_ROOT = <repo>
"""

import os

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BACKEND_DIR = os.path.abspath(os.path.join(APP_DIR, ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(BACKEND_DIR, ".."))

FRONTEND_DIR = os.path.join(PROJECT_ROOT, "frontend")
BENCHMARK_DIR = os.path.join(PROJECT_ROOT, "benchmark")
SCRIPTS_DIR = os.path.join(BACKEND_DIR, "scripts")

# Build artifacts (gitignored). The catalog index lives here.
DATA_DIR = os.environ.get("FSA_DATA_DIR") or os.path.join(PROJECT_ROOT, "data")
CATALOG_INDEX_DIR = os.environ.get("FSA_INDEX_DIR") or os.path.join(DATA_DIR, "catalog_index")

BENCHMARK_RESULTS_PATH = os.path.join(BENCHMARK_DIR, "results.json")
TEST_QUERIES_PATH = os.path.join(BENCHMARK_DIR, "test_queries.json")
