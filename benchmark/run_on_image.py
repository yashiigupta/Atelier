"""
Run the FULL live pipeline on a local image file — the real end-to-end task
(decomposition + segmentation + parallel deep search + CLIP + Gemini verify).

Use this with real-world photos (mirror selfies, street shots) to see what a
user actually gets, as opposed to the curated benchmark queries.

Usage:
    cd backend
    # (A) Auto-decompose with Gemini:
    ../venv/bin/python ../benchmark/run_on_image.py ../benchmark/test_images/outfit1.jpg
    ../venv/bin/python ../benchmark/run_on_image.py ../benchmark/test_images/outfit1.jpg --hint "the rust kurti and the blue jeans"

    # (B) Manual item labels — SKIPS Gemini decomposition (use when the daily
    #     Gemini quota is exhausted, or to control exactly what is searched).
    #     Format per --item:  Category:Color[:Gender[:Fabric[:Pattern[:Fit]]]]
    ../venv/bin/python ../benchmark/run_on_image.py ../benchmark/test_images/outfit1.jpg \
        --item "Kurti:Rust Orange:Women:Rayon:Embroidered" \
        --item "Jeans:Blue:Women::::Wide Leg"
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))


from app.planner.planner import RetrievalPlanner
from app.schemas.fashion import ClothingItem


def parse_items(argv):
    """Builds ClothingItems from repeated --item Category:Color:Gender:... flags."""
    items = []
    for i, a in enumerate(argv):
        if a == "--item" and i + 1 < len(argv):
            parts = (argv[i + 1].split(":") + [""] * 6)[:6]
            category, color, gender, fabric, pattern, fit = [p.strip() for p in parts]
            items.append(ClothingItem(
                id=len(items) + 1,
                category=category or "Clothing",
                color=color or "",
                gender=gender or "Women",
                fabric=fabric or None,
                pattern=pattern or None,
                fit=fit or None,
                confidence=1.0,
            ))
    return items or None


async def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print("Usage: run_on_image.py <image_path> [--hint \"...\"] [--threshold 0.9]")
        return
    path = args[0]
    hint = None
    threshold = 0.90
    for i, a in enumerate(sys.argv):
        if a == "--hint" and i + 1 < len(sys.argv):
            hint = sys.argv[i + 1]
        if a == "--threshold" and i + 1 < len(sys.argv):
            threshold = float(sys.argv[i + 1])

    items = parse_items(sys.argv)

    with open(path, "rb") as f:
        data = f.read()
    print(f"Loaded {path} ({len(data)} bytes), threshold={threshold}, hint={hint!r}")
    if items:
        print(f"Manual items (Gemini decomposition skipped): "
              f"{[(it.category, it.color) for it in items]}")
    print()

    planner = RetrievalPlanner(confidence_threshold=threshold)
    queue = asyncio.Queue()
    # execute_search takes validated bytes directly — no UploadFile wrapper needed.
    task = asyncio.create_task(planner.execute_search(data, queue, items=items, hint=hint))

    final = None
    while not task.done() or not queue.empty():
        try:
            event = await asyncio.wait_for(queue.get(), timeout=1.0)
        except asyncio.TimeoutError:
            continue
        ev, data_ = event["event"], event["data"]
        if ev == "worker_update":
            print("  ·", data_.get("message", "")[:120])
        elif ev == "decomposition_complete":
            items = data_.get("items", [])
            print(f"DECOMPOSED into {len(items)} item(s):")
            for it in items:
                print(f"   - [{it['id']}] {it.get('gender','')} {it.get('color','')} "
                      f"{it.get('category','')} (fabric={it.get('fabric')}, pattern={it.get('pattern')}, fit={it.get('fit')})")
            print()
        elif ev == "worker_spawned":
            print(f"WORKER {data_.get('category')}")
        elif ev == "finished":
            final = data_
        elif ev == "error":
            print("ERROR:", data_.get("message"))
    await task

    print("\n" + "=" * 72)
    print("FINAL RESULTS")
    print("=" * 72)
    if final:
        for item_id, match in (final.get("matches") or {}).items():
            if not match:
                print(f"item {item_id}: no match")
                continue
            p = match["product"]
            s = match["sub_scores"]
            print(f"\n[{item_id}] {p['marketplace']} | {int(match['fars_score']*100)}% FARS "
                  f"(visual {int(s['visual']*100)}%, color {int(s['color']*100)}%)")
            print(f"    {p['brand']} — {p['title'][:80]}")
            print(f"    ₹{p['price']}  {p['url'][:95]}")
            print(f"    {match['explanation'][:220]}")


# App modules log through the `app` logger. Only main.py configures a handler, so
# without this a CLI run silently drops every INFO/DEBUG line the pipeline emits
# (model loaded, crops taken, scrapers blocked) and shows only WARNING+ via
# logging.lastResort. This script's own print() output is unaffected.
try:
    from app.core.logging_config import configure_logging
    configure_logging()
except Exception:
    pass


if __name__ == "__main__":
    asyncio.run(main())
