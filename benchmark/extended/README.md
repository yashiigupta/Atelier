# Extended benchmark: real-world photos (hard split)

The primary benchmark (`benchmark/test_queries.json`, Q1–Q10) uses catalog-style
query images. This folder holds the **hard split**: 15 additional queries
(Q11–Q25) whose query images are real Pinterest screenshots and phone photos —
mirror selfies, street shots, cluttered backgrounds. This is the distribution
the product is ultimately aimed at, and it is substantially harder.

All 15 queries carry human-labelled ground truth (same grading protocol as the
primary set: shuffled, score-blind grading via `backend/scripts/label_ui.py`).
Query images live in `../test_images/q11.jpg` … `q25.jpg`.

## Measured results on this split (2026-08-01)

| System | Top-1 | Notes |
|---|---|---|
| Google Lens (manual protocol) | **80%** | `baselines_realworld.json`; judged AI-first-pass + human-verified, purchasable-in-India rubric |
| This system (presented pick) | **33%** | after post-hoc grading of the run's top picks; the raw label-matched number was 13% |

The gap is architectural, not a tuning issue: Lens generates candidates by
reverse-image search over the indexed web, while this system reformulates text
queries into six marketplaces plus a ~1k-product visual index. On this split the
index contributed only +4 points (vs +30 on the catalog split) because it does
not cover these products. Closing the gap means visual candidate generation at
scale — a much larger index or an external visual-search candidate source.

## Running this split

Replace the primary query file and re-run:

```bash
cp benchmark/extended/test_queries_realworld.json benchmark/test_queries.json
cp benchmark/extended/baselines_realworld.json benchmark/baselines.json
cd backend && ../venv/bin/python -c "import sys; sys.path.insert(0,'..'); \
  from benchmark.benchmark_runner import run_evaluation_suite_sync; run_evaluation_suite_sync()"
```

(Restore the originals from git afterwards.)
