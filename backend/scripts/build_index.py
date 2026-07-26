"""
Build the OWN visual catalog index (Phase 2 of the visual-search plan).

Pipeline:
  seed-crawl marketplaces (Myntra + Amazon by default) across a spread of
  fashion queries  ->  dedupe products  ->  download product images  ->
  embed with the ACTIVE model (see embedding_ranker; FashionCLIP by default)
  ->  persist a CatalogIndex.

The index is stamped with the model that built it, and index_source refuses to
use it under a different model — cosines across models are meaningless.

This is a *seeded breadth* crawl, not a full catalog dump: it reuses the tested
scrapers to pull real, image-bearing listings across categories, which is enough
to stand up a working reverse-image index you can grow over time by adding
queries / marketplaces / pages.

Run (from repo root, with the venv that has torch + the model deps):
    ./venv/bin/python backend/scripts/build_index.py
Options:
    --marketplaces myntra,amazon      which scrapers to crawl
    --queries-file path.txt           one seed query per line (else built-in list)
    --max-per-query 45                cap products kept per (query, marketplace)
    --out <dir>                       output index dir (default data/catalog_index)
    --limit-total 0                   optional hard cap on total products (0 = no cap)
"""

import argparse
import asyncio
import os
import sys

import httpx

# Make `app` importable when run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, BACKEND)

from app.tools.search.marketplace_tool import (  # noqa: E402
    MyntraScraper, AmazonScraper, FlipkartScraper, AjioScraper, MeeshoScraper,
    SavanaScraper,
)
from app.tools.ranking import embedding_ranker  # noqa: E402
from app.tools.search.visual.catalog_index import CatalogIndex  # noqa: E402
from app.tools.search.visual.index_source import DEFAULT_INDEX_DIR  # noqa: E402

# Write to the SAME location the runtime reads from, so a freshly built index
# is picked up automatically.
DEFAULT_OUT = DEFAULT_INDEX_DIR

SCRAPERS = {
    "myntra": MyntraScraper,
    "amazon": AmazonScraper,
    "flipkart": FlipkartScraper,
    "ajio": AjioScraper,
    "meesho": MeeshoScraper,
    # Savana was missing here even though it is one of the six searched
    # marketplaces. It is a DuckDuckGo-routed source, so it yields ~6 listings
    # per query rather than dozens, and DDG rate-limits (HTTP 202) under a long
    # crawl — expect thin, slow contribution. Worth including for coverage of
    # styles the big marketplaces don't carry, not for volume.
    "savana": SavanaScraper,
}

# Broad seed queries so the index spans the catalog. Grow this list to grow
# coverage — recall of the whole system is bounded by what's indexed.
DEFAULT_QUERIES = [
    "women anarkali kurta pant dupatta set", "women cotton kurta set with dupatta",
    "women kurti", "women palazzo suit set", "women saree", "women lehenga choli",
    "women co-ord set", "women dress", "women jeans", "women kurta salwar suit",
    "women heels", "women sandals", "women handbag",
    "men kurta pajama set", "men shirt", "men jeans", "men t-shirt", "men sneakers",
]

# Image-download headers shared with the live pipeline, so the User-Agent has a
# single definition — see fetch_engine.image_headers().
from app.tools.search import fetch_engine  # noqa: E402

IMG_HEADERS = fetch_engine.image_headers()


async def crawl(marketplaces, queries, max_per_query):
    """Returns a de-duplicated list of product dicts across all scrapers/queries."""
    scrapers = {m: SCRAPERS[m]() for m in marketplaces if m in SCRAPERS}
    seen, products = set(), []

    for q in queries:
        tasks = [s.search(q, "", "") for s in scrapers.values()]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for res in results:
            if isinstance(res, Exception):
                print(f"  scrape error for '{q}': {res}")
                continue
            for p in res[:max_per_query]:
                key = (p.url or "").split("?")[0]
                if not key or not p.image_url or key in seen:
                    continue
                seen.add(key)
                products.append({
                    "title": p.title, "brand": p.brand, "price": p.price,
                    "url": p.url, "image_url": p.image_url,
                    "marketplace": p.marketplace, "availability": p.availability,
                })
        print(f"  '{q}': running total {len(products)} unique products")
    return products


async def download_images(products, concurrency=24):
    sem = asyncio.Semaphore(concurrency)

    async def fetch(p):
        async with sem:
            try:
                async with httpx.AsyncClient(headers=IMG_HEADERS, timeout=10, follow_redirects=True) as c:
                    r = await c.get(p["image_url"])
                    if r.status_code == 200 and len(r.content) > 500:
                        return r.content
            except Exception:
                return None
        return None

    return await asyncio.gather(*(fetch(p) for p in products))


async def build_or_refresh(marketplaces, queries, max_per_query=45, out_dir=DEFAULT_OUT,
                           append=False, limit_total=0) -> dict:
    """Crawl -> embed -> persist. If append=True, load the existing index and
    add only products whose URL isn't already present (incremental refresh).
    Returns a stats dict. Importable so the API can trigger it too."""
    if not embedding_ranker.is_available():
        msg = "embedding model unavailable (need torch + transformers + model deps)"
        print(f"ERROR: {msg}. Aborting.")
        return {"status": "error", "error": msg}
    model_id = embedding_ranker.active_model_id()

    index = None
    existing = set()
    if append:
        index = CatalogIndex.load(out_dir)
        if index is not None:
            if index.model_id and index.model_id != model_id:
                msg = (f"existing index model '{index.model_id}' != active '{model_id}'; "
                       "refusing to append. Rebuild without --append.")
                print(f"ERROR: {msg}")
                return {"status": "error", "error": msg}
            existing = index.existing_urls()
            print(f"Append mode: existing index has {index.count()} products.")
    if index is None:
        index = CatalogIndex(model_id=model_id)

    print(f"Crawling {marketplaces} across {len(queries)} seed queries (model {model_id})...")
    products = await crawl(marketplaces, queries, max_per_query)
    # Skip products already indexed (incremental)
    products = [p for p in products if (p["url"] or "").split("?")[0] not in existing]
    if limit_total and len(products) > limit_total:
        products = products[:limit_total]
    print(f"{len(products)} NEW products to add. Downloading images...")

    images = await download_images(products)
    pairs = [(p, img) for p, img in zip(products, images) if img]
    print(f"{len(pairs)}/{len(products)} images downloaded. Embedding...")

    BATCH, added = 64, 0
    for i in range(0, len(pairs), BATCH):
        chunk = pairs[i:i + BATCH]
        vecs = await embedding_ranker.embed_images([img for _, img in chunk])
        add_vecs, add_meta = [], []
        for (p, _img), v in zip(chunk, vecs):
            if v is not None:
                add_vecs.append(v)
                add_meta.append(p)
        if add_vecs:
            index.add(add_vecs, add_meta)
            added += len(add_vecs)
        print(f"  embedded {min(i + BATCH, len(pairs))}/{len(pairs)} (added {added})")

    if index.count() == 0:
        print("ERROR: index empty; not saved.")
        return {"status": "error", "error": "nothing indexed"}

    os.makedirs(out_dir, exist_ok=True)
    index.save(out_dir)
    print(f"DONE: index now has {index.count()} products (added {added}) at {out_dir}")
    return {"status": "ok", "added": added, "total": index.count(),
            "model_id": model_id, "out_dir": out_dir}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--marketplaces", default="myntra,amazon")
    ap.add_argument("--queries-file", default=None)
    ap.add_argument("--max-per-query", type=int, default=45)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--limit-total", type=int, default=0)
    ap.add_argument("--append", action="store_true",
                    help="incremental refresh: keep existing index, add only new products")
    args = ap.parse_args()

    marketplaces = [m.strip().lower() for m in args.marketplaces.split(",") if m.strip()]
    queries = DEFAULT_QUERIES
    if args.queries_file:
        with open(args.queries_file) as f:
            queries = [ln.strip() for ln in f if ln.strip()]

    await build_or_refresh(marketplaces, queries, args.max_per_query,
                           args.out, append=args.append, limit_total=args.limit_total)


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
