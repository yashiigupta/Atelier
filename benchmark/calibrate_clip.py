"""
Fits the CLIP cosine -> visual-score calibration on REAL pairs.

Data collection (fully automatic, live):
- For a spread of garment categories, scrape Myntra search results and open
  each product's page, which carries 4-6 DISTINCT photos of the same garment
  (different angles / model poses).
- POSITIVE pair  = (photo A of product P, photo B of the same product P).
  Photo A is run through FASHN garment segmentation first — exactly what the
  live pipeline does to the user's query image.
- HARD NEGATIVE  = (segmented photo A of product P, photo of a DIFFERENT
  product from the same search — same category, usually same color).

Fit: logistic regression P(same garment | cosine) by maximum likelihood
(simple gradient descent, no sklearn). The fitted (a, b) is written to
backend/app/tools/ranking/clip_calibration.json, which embedding_ranker
loads automatically.

Run:
    cd backend && ../venv/bin/python ../benchmark/calibrate_clip.py
"""

import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from app.tools.search.marketplace_tool import MyntraScraper, MarketplaceScraper
from app.tools.ranking import embedding_ranker
from app.tools.vision.segmentation import OutfitSegmentation

CALIBRATION_OUT = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "backend", "app", "tools", "ranking", "clip_calibration.json"
))
REPORT_OUT = os.path.join(os.path.dirname(__file__), "calibration_report.json")

# Diverse categories so the fit isn't kurta-specific
SEARCHES = [
    ("women blue kurta set with dupatta", "Kurta Set"),
    ("women red anarkali kurta set", "Kurta Set"),
    ("women blue jeans", "Jeans"),
    ("men white formal shirt", "Shirt"),
    ("women black dress", "Dress"),
    ("women brown sandals", "Sandals"),
    ("men navy blue tshirt", "T-shirt"),
    ("women pink saree", "Saree"),
]
PRODUCTS_PER_SEARCH = 3
NEGATIVES_PER_QUERY = 3


async def fetch_pdp_images(url: str, scraper: MarketplaceScraper, limit: int = 3):
    """Returns up to `limit` distinct image URLs from a Myntra product page."""
    response = await scraper.fetch(url)
    if not response:
        return []
    html = response.text
    key = "window.__myx = "
    idx = html.find(key)
    if idx == -1:
        return []
    start = idx + len(key)
    depth, end = 0, -1
    for i in range(start, len(html)):
        if html[i] == "{":
            depth += 1
        elif html[i] == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end == -1:
        return []
    try:
        data = json.loads(html[start:end])
    except Exception:
        return []
    urls = []
    for album in data.get("pdpData", {}).get("media", {}).get("albums", []):
        for img in album.get("images", []):
            u = img.get("imageURL") or img.get("src") or ""
            if u.startswith("http") and u not in urls:
                urls.append(u)
    return urls[:limit]


async def download(url: str, scraper: MarketplaceScraper):
    response = await scraper.fetch(url, timeout=10)
    if response and len(response.content) > 500:
        return response.content
    return None


async def segment_query(image_bytes: bytes, category: str):
    """Runs the query-side image through the SAME segmentation path the live
    pipeline uses. Falls back to the raw image if the mask is too small."""
    try:
        seg = OutfitSegmentation(image_bytes)
        if await seg.parse():
            crop = seg.crop_for_category(category)
            if crop:
                return crop
    except Exception as e:
        print("  segmentation failed:", e)
    return image_bytes


# Soft targets: the FARS visual score means "looks the same", not "is the same
# SKU". A different product that looks near-identical deserves a mid-high
# score, so same-search pairs are calibrated to 0.55, not 0.
TARGET_SAME_PRODUCT = 0.95
TARGET_SAME_STYLE = 0.55
TARGET_DIFFERENT = 0.05


def fit_logistic(cosines, targets, lr=2.0, iters=8000):
    """Cross-entropy fit with soft labels: score = sigmoid(a*cos + b)."""
    import math
    a, b = 10.0, -7.0  # sane init
    n = len(cosines)
    for _ in range(iters):
        ga = gb = 0.0
        for x, y in zip(cosines, targets):
            p = 1.0 / (1.0 + math.exp(-(a * x + b)))
            ga += (p - y) * x
            gb += (p - y)
        a -= lr * ga / n
        b -= lr * gb / n
    return a, b


# --------------------------------------------------------------------------- #
# Held-out evaluation.
#
# This script used to fit on the full set and then "evaluate" by printing
# score() at the medians OF THE SAME ARRAYS it had just fitted. Every quality
# figure it emitted was a training-set figure, which is exactly how a weak
# separator looks strong. The split below is stratified per group and seeded, so
# the reported numbers are reproducible and honest.
# --------------------------------------------------------------------------- #

SPLIT_SEED = 20260730
TEST_FRACTION = 0.30
EVAL_BINS = 5   # few bins: the whole dataset is ~70 pairs


def split_group(xs, test_fraction=TEST_FRACTION, seed=SPLIT_SEED):
    """Deterministic (train, test) split of one label group."""
    import random
    xs = list(xs)
    random.Random(seed).shuffle(xs)
    n_test = int(round(len(xs) * test_fraction))
    # Never let a group vanish from either side.
    n_test = max(1, min(len(xs) - 1, n_test)) if len(xs) >= 2 else 0
    return xs[n_test:], xs[:n_test]


def mann_whitney_auc(pos, neg):
    """P(a random positive scores above a random negative). 0.5 = chance.

    This is the number that says whether the cosine can separate same-product
    from same-style at all — which the medians alone hide, because the two
    distributions overlap heavily."""
    if not pos or not neg:
        return None
    wins = ties = 0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1
            elif p == n:
                ties += 1
    return (wins + 0.5 * ties) / (len(pos) * len(neg))


def best_threshold_accuracy(pos, neg):
    """Best accuracy any single cosine threshold can achieve, and the majority
    -class baseline it must beat to mean anything."""
    if not pos or not neg:
        return None
    total = len(pos) + len(neg)
    baseline = max(len(pos), len(neg)) / total
    best_acc, best_t = 0.0, None
    for t in sorted(set(pos + neg)):
        acc = (sum(1 for p in pos if p >= t) + sum(1 for n in neg if n < t)) / total
        if acc > best_acc:
            best_acc, best_t = acc, t
    return {"accuracy": round(best_acc, 3), "threshold": round(best_t, 4),
            "majority_baseline": round(baseline, 3),
            "lift_over_baseline": round(best_acc - baseline, 3)}


def calibration_error(pairs, bins=EVAL_BINS):
    """Multi-bin ECE over (predicted_score, target) pairs."""
    if not pairs:
        return None
    n, total = len(pairs), 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        chunk = [(s, y) for s, y in pairs
                 if (lo <= s < hi) or (i == bins - 1 and s == hi)]
        if not chunk:
            continue
        mean_s = sum(s for s, _ in chunk) / len(chunk)
        mean_y = sum(y for _, y in chunk) / len(chunk)
        total += (len(chunk) / n) * abs(mean_s - mean_y)
    return round(total, 4)


def evaluate(a, b, pos, neg, easy):
    """Metrics for a fitted (a, b) on one data split."""
    import math

    def score(c):
        return 1.0 / (1.0 + math.exp(-(a * c + b)))

    pairs = ([(score(c), TARGET_SAME_PRODUCT) for c in pos]
             + [(score(c), TARGET_SAME_STYLE) for c in neg]
             + [(score(c), TARGET_DIFFERENT) for c in easy])
    return {
        "n": {"positives": len(pos), "hard_negatives": len(neg), "easy_negatives": len(easy)},
        "auc_same_product_vs_same_style": (
            round(mann_whitney_auc(pos, neg), 4) if mann_whitney_auc(pos, neg) is not None else None),
        "auc_same_product_vs_cross_category": (
            round(mann_whitney_auc(pos, easy), 4) if mann_whitney_auc(pos, easy) is not None else None),
        "best_single_threshold": best_threshold_accuracy(pos, neg),
        "ece": calibration_error(pairs),
        "mean_score": {
            "positives": round(sum(score(c) for c in pos) / len(pos), 4) if pos else None,
            "hard_negatives": round(sum(score(c) for c in neg) / len(neg), 4) if neg else None,
            "easy_negatives": round(sum(score(c) for c in easy) / len(easy), 4) if easy else None,
        },
    }


async def main():
    scraper = MarketplaceScraper()
    myntra = MyntraScraper()

    positives, negatives = [], []  # raw cosine lists (same product / same style)
    easy_negatives = []            # cross-category pairs
    crops_by_category = {}         # category -> [segmented query crops]
    images_by_category = {}        # category -> [raw product images]

    for query, category in SEARCHES:
        print(f"== {query}")
        try:
            products = await myntra.search(query, category, "")
        except Exception as e:
            print("  search failed:", e)
            continue
        products = products[:PRODUCTS_PER_SEARCH + 2]

        # Collect (product, [distinct image URLs]) for products with >= 2 photos
        enriched = []
        for p in products:
            urls = await fetch_pdp_images(p.url, scraper)
            if len(urls) >= 2:
                enriched.append((p, urls))
            if len(enriched) >= PRODUCTS_PER_SEARCH:
                break

        for i, (p, urls) in enumerate(enriched):
            img_a = await download(urls[0], scraper)
            img_b = await download(urls[1], scraper)
            if not img_a or not img_b:
                continue

            query_crop = await segment_query(img_a, category)
            crops_by_category.setdefault(category, []).append(query_crop)
            images_by_category.setdefault(category, []).append(img_b)

            # Positive: same product, different photo
            candidates = [img_b]
            # Hard negatives: other products from the same search
            neg_count = 0
            for j, (p2, urls2) in enumerate(enriched):
                if j == i or neg_count >= NEGATIVES_PER_QUERY:
                    continue
                neg_img = await download(urls2[0], scraper)
                if neg_img:
                    candidates.append(neg_img)
                    neg_count += 1

            cosines = await embedding_ranker.raw_cosines(query_crop, candidates)
            if cosines[0] is not None:
                positives.append(cosines[0])
                print(f"  + {p.title[:50]}: pos cos {cosines[0]:.3f}, "
                      f"negs {[round(c,3) for c in cosines[1:] if c is not None]}")
            for c in cosines[1:]:
                if c is not None:
                    negatives.append(c)

    # Cross-category easy negatives: a kurta crop vs jeans/sandals/saree photos
    # anchor the LOW end of the calibration curve.
    categories = [c for c in crops_by_category if crops_by_category[c]]
    for ci, cat in enumerate(categories):
        crop = crops_by_category[cat][0]
        others = []
        for cat2 in categories:
            if cat2 != cat and images_by_category.get(cat2):
                others.append(images_by_category[cat2][0])
            if len(others) >= 3:
                break
        if others:
            cosines = await embedding_ranker.raw_cosines(crop, others)
            for c in cosines:
                if c is not None:
                    easy_negatives.append(c)

    print(f"\nCollected {len(positives)} positives, {len(negatives)} hard negatives, {len(easy_negatives)} easy negatives")
    if len(positives) < 10 or len(negatives) < 10:
        print("Not enough pairs collected — aborting without writing calibration.")
        return

    def stats(xs):
        xs = sorted(xs)
        return {
            "n": len(xs),
            "min": round(xs[0], 3),
            "p25": round(xs[len(xs)//4], 3),
            "median": round(xs[len(xs)//2], 3),
            "p75": round(xs[3*len(xs)//4], 3),
            "max": round(xs[-1], 3),
        }

    pos_stats, neg_stats = stats(positives), stats(negatives)
    easy_stats = stats(easy_negatives) if easy_negatives else {}
    print("same-product pairs :", pos_stats)
    print("same-style pairs   :", neg_stats)
    print("cross-category     :", easy_stats)

    def build(pos, neg, easy):
        return (pos + neg + easy,
                [TARGET_SAME_PRODUCT] * len(pos)
                + [TARGET_SAME_STYLE] * len(neg)
                + [TARGET_DIFFERENT] * len(easy))

    # ---- Held-out evaluation: fit on TRAIN only, measure on TEST ------------
    pos_tr, pos_te = split_group(positives)
    neg_tr, neg_te = split_group(negatives)
    easy_tr, easy_te = split_group(easy_negatives)

    print(f"\nSplit (seed {SPLIT_SEED}, {int(TEST_FRACTION*100)}% test): "
          f"train {len(pos_tr)}/{len(neg_tr)}/{len(easy_tr)}  "
          f"test {len(pos_te)}/{len(neg_te)}/{len(easy_te)}  "
          f"(positives/hard-negatives/easy-negatives)")

    cos_tr, tgt_tr = build(pos_tr, neg_tr, easy_tr)
    a_tr, b_tr = fit_logistic(cos_tr, tgt_tr)
    train_eval = evaluate(a_tr, b_tr, pos_tr, neg_tr, easy_tr)
    heldout_eval = evaluate(a_tr, b_tr, pos_te, neg_te, easy_te)

    def show(name, ev):
        bt = ev["best_single_threshold"] or {}
        print(f"  {name:9s} AUC(product vs style) {ev['auc_same_product_vs_same_style']}   "
              f"ECE {ev['ece']}   "
              f"best-threshold acc {bt.get('accuracy')} vs baseline {bt.get('majority_baseline')} "
              f"(lift {bt.get('lift_over_baseline')})")

    print("Fitted on TRAIN only:")
    show("train", train_eval)
    show("HELD-OUT", heldout_eval)
    print("  -> the HELD-OUT row is the only one that describes unseen data. If AUC there is "
          "near 0.5, the cosine cannot separate same-product from same-style and no "
          "calibration curve will fix that — it is the measured argument for the VLM "
          "verification stage.")

    # ---- Ship a full-data fit, report held-out numbers ---------------------
    # Standard practice: the held-out split estimates quality, the shipped
    # parameters use all the data. Both are recorded so the distinction is
    # never lost again.
    cos_all, tgt_all = build(positives, negatives, easy_negatives)
    a, b = fit_logistic(cos_all, tgt_all)
    print(f"\nShipped (full-data) fit: a={a:.3f}, b={b:.3f}   "
          f"[train-only fit was a={a_tr:.3f}, b={b_tr:.3f}]")

    import math
    def score(c):
        return 1.0 / (1.0 + math.exp(-(a * c + b)))
    for label, s in [("cross-category median", easy_stats.get("median")),
                     ("same-style median", neg_stats["median"]),
                     ("same-product median", pos_stats["median"]),
                     ("same-product p75", pos_stats["p75"])]:
        if s is not None:
            print(f"  score at {label} ({s}): {score(s):.3f}")

    active_model = embedding_ranker.active_model_id()
    with open(CALIBRATION_OUT, "w") as f:
        json.dump({
            "type": "logistic", "a": round(a, 4), "b": round(b, 4),
            # Calibration is model-specific: embedding_ranker only applies it
            # when this id matches the active model. A file WITHOUT this key is
            # rejected on every load and silently replaced by a linear default,
            # so never write one.
            "model": active_model,
            "model_provenance": "recorded at fit time from embedding_ranker.active_model_id()",
            "fitted_on": {
                "positives": len(positives),
                "hard_negatives": len(negatives),
                "easy_negatives": len(easy_negatives),
                "note": "parameters fitted on ALL pairs; quality estimated on the held-out split below",
            },
            "heldout_quality": {
                "split_seed": SPLIT_SEED,
                "test_fraction": TEST_FRACTION,
                **{k: heldout_eval[k] for k in
                   ("n", "auc_same_product_vs_same_style", "best_single_threshold", "ece")},
            },
            "method": "same-product multi-photo positives vs same-search hard negatives, query side FASHN-segmented"
        }, f, indent=2)
    with open(REPORT_OUT, "w") as f:
        json.dump({
            "model": active_model,
            "positives": pos_stats, "negatives": neg_stats,
            "easy_negatives": easy_stats,
            "shipped_fit": {"a": a, "b": b, "fitted_on": "all pairs"},
            "train_only_fit": {"a": a_tr, "b": b_tr},
            "split": {"seed": SPLIT_SEED, "test_fraction": TEST_FRACTION},
            "train_eval": train_eval,
            "heldout_eval": heldout_eval,
            "raw_positives": [round(x, 4) for x in positives],
            "raw_negatives": [round(x, 4) for x in negatives],
            "raw_easy_negatives": [round(x, 4) for x in easy_negatives],
        }, f, indent=2)
    print(f"Wrote {CALIBRATION_OUT}")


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
