"""
Build a browser labelling page for the whole benchmark query set.

WHY A BROWSER PAGE (a terminal table would not work)

A terminal table of titles and URLs is not gradeable: you
cannot judge "is this the same kurta as the photo?" from a title string, so
labelling that way is both slow and inaccurate — which is how a ground-truth set
ends up either unfinished or wrong.

This collects the candidate pool once, then writes a SELF-CONTAINED HTML page
with the query image and every candidate photo side by side, three grade buttons
each, and a JSON blob to copy back. Product images are embedded as data URIs
because marketplaces routinely 403 hot-linked images, and a labelling page with
broken thumbnails is worse than no page.

THREE THINGS IT DOES FOR ACCURACY, NOT CONVENIENCE

  1. Candidate order is SHUFFLED (fixed seed, so the page is reproducible).
     Grading a ranked list rewards whatever the ranker already believed —
     position bias would inflate the very metric this set is meant to test.
  2. FARS scores are NOT shown. You are the ground truth; seeing the system's
     own confidence first anchors the judgement to it.
  3. Which marketplace and which retrieval policy produced a candidate is not
     shown either, so neither can be flattered.

Verification (the VLM step) is not needed here and is expected to be skipped when
quota is exhausted — labelling depends on the candidate POOL, and the pool comes
from scraping plus embedding rank, neither of which touches the provider.

Usage (from repo root):
    ./venv/bin/python backend/scripts/label_ui.py            # all queries
    ./venv/bin/python backend/scripts/label_ui.py --top 15
    ./venv/bin/python backend/scripts/label_ui.py --query-id 1 --query-id 2
    ./venv/bin/python backend/scripts/label_ui.py --queries PATH   # other query file
    ./venv/bin/python backend/scripts/label_ui.py --strategy agent # agent's pool

Then open benchmark/labelling.html, grade, and paste the JSON back via:
    ./venv/bin/python backend/scripts/label_ui.py --apply pasted.json
(--apply writes into the same --queries file the page was built from.)

LABELS ARE MERGED, NOT OVERWRITTEN

Every shown candidate ends up in exactly one list: known_product_urls (exact),
related_product_urls (close) or judged_irrelevant_urls (wrong), so "judged
irrelevant" can be told apart from "never looked at". A later pass only shows
products not judged yet, and --apply adds to the earlier labels. Two-pass
labelling, e.g. the ladder's pool first and then what the agent surfaced:
    label_ui.py --strategy ladder     # grade the page, then --apply labels.json
    label_ui.py --strategy agent      # shows only new products; --apply again
    label_ui.py --queries benchmark/extended/test_queries_realworld.json
    label_ui.py --queries benchmark/extended/test_queries_realworld.json --apply labels.json
"""

import argparse
import asyncio
import base64
import html
import io
import json
import os
import random
import sys

import httpx

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(BACKEND, ".."))
sys.path.insert(0, BACKEND)
sys.path.insert(0, ROOT)

from app.schemas.fashion import ClothingItem  # noqa: E402
from app.planner.worker import RetrievalWorker  # noqa: E402
# Shared with the benchmark so there is one definition of each: the SAME URL
# identity it matches labels on (strips Amazon's `/ref=sr_1_N` and tracking
# query strings), the same "already judged" set, and the same image-path rule.
from benchmark.benchmark_runner import (  # noqa: E402
    _local_image_path, _norm_url, judged_urls,
)

TEST_QUERIES = os.path.join(ROOT, "benchmark", "test_queries.json")
OUT_HTML = os.path.join(ROOT, "benchmark", "labelling.html")

# Fixed so re-running produces the same page. A random shuffle per run would mean
# two labelling sessions disagreed about ordering for no reason.
SHUFFLE_SEED = 20260731


async def _load_crop(image, category, bbox=None):
    """Reference image -> garment crop, mirroring the live planner."""
    if not image:
        return None
    try:
        if image.startswith("http"):
            from app.tools.search import fetch_engine
            async with httpx.AsyncClient(headers=fetch_engine.image_headers(),
                                         timeout=15, follow_redirects=True) as c:
                r = await c.get(image)
                data = r.content if r.status_code == 200 else None
        else:
            # Relative paths resolve against benchmark/ whichever query file they
            # came from, so the real-photo queries' "test_images/q11.jpg" works.
            with open(_local_image_path(image), "rb") as f:
                data = f.read()
        if not data:
            return None
        from app.tools.vision.segmentation import OutfitSegmentation
        seg = OutfitSegmentation(data)
        if await seg.parse():
            crop = seg.crop_for_category(category, bbox)
            if crop:
                return crop
        from PIL import Image
        img = Image.open(io.BytesIO(data)).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()
    except Exception as e:
        print(f"  (crop failed: {e})")
        return None


def _thumb(raw, box=260):
    """Shrink to a data URI. Full-size photos would make a 10-query page ~40MB."""
    if not raw:
        return None
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(raw))
        if img.mode != "RGB":
            img = img.convert("RGB")
        img.thumbnail((box, box))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=72)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return None


async def collect(q, top, strategy="ladder"):
    """Candidate pool for one query, with thumbnails.

    Products already judged for this query are skipped (before counting toward
    `top`), so a second pass only shows what is new."""
    item = ClothingItem(
        id=q["query_id"], category=q["category"], color=q["color"],
        fabric=q.get("fabric"), pattern=q.get("pattern"), fit=q.get("fit"),
        sleeve=q.get("sleeve"), neckline=q.get("neckline"), length=q.get("length"),
        gender=q.get("gender", "Women"), confidence=1.0,
    )
    crop = await _load_crop(q.get("query_image_url"), q["category"],
                            q.get("bounding_box"))

    # 0.99 so the confidence early-stop never fires: we want the widest pool the
    # policy can produce, because an unlabelled relevant product silently
    # becomes a false negative in every metric computed later.
    worker = RetrievalWorker(item_id=q["query_id"], query_item=item,
                             crop_bytes=crop, confidence_threshold=0.99,
                             search_strategy=strategy)
    await worker.execute()

    # Dedupe on the SAME identity the benchmark will use to match labels. Amazon
    # returns one product at several search positions with a different
    # `/ref=sr_1_N` each time; without this you grade the same kurta three times
    # and each copy counts separately toward precision@k.
    already = judged_urls(q)
    cands, seen, skipped = [], set(), 0
    for m in worker.ranked_matches:
        if len(cands) >= top:
            break
        p = m.product
        key = _norm_url(p.url)
        if key in seen:
            continue
        seen.add(key)
        if key in already:
            skipped += 1
            continue
        raw = await worker.fetch_image_bytes(p.image_url)
        cands.append({
            "url": key,
            "title": p.title[:120],
            "brand": p.brand,
            "price": p.price,
            "thumb": _thumb(raw),
        })

    random.Random(SHUFFLE_SEED + q["query_id"]).shuffle(cands)
    return {
        "query_id": q["query_id"],
        "spec": " ".join(str(x) for x in [q.get("gender", ""), q.get("color", ""),
                                          q.get("category", "")] if x).strip(),
        "attrs": {k: q.get(k) for k in
                  ("fabric", "pattern", "fit", "sleeve", "neckline", "length")
                  if q.get(k)},
        "query_thumb": _thumb(crop, box=320),
        "candidates": cands,
        "pool_size": len(worker.ranked_matches),
        "already_judged": skipped,
    }


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #

PAGE_CSS = """
*{box-sizing:border-box}
body{font:15px/1.5 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
     margin:0;background:#f6f6f7;color:#1a1a1a}
header{position:sticky;top:0;z-index:20;background:#fff;border-bottom:1px solid #ddd;
       padding:12px 20px;display:flex;gap:20px;align-items:center;flex-wrap:wrap}
header h1{font-size:16px;margin:0}
.count{font-variant-numeric:tabular-nums;color:#555}
button{font:inherit;padding:7px 14px;border-radius:7px;border:1px solid #bbb;
       background:#fff;cursor:pointer}
button.primary{background:#1a1a1a;color:#fff;border-color:#1a1a1a}
.rubric{background:#fffbe6;border:1px solid #f0dca0;border-radius:8px;
        padding:12px 16px;margin:16px 20px}
.rubric b{display:inline-block;min-width:1.4em}
section.query{margin:26px 20px;background:#fff;border:1px solid #ddd;border-radius:10px;
              overflow:hidden}
.qhead{display:flex;gap:18px;padding:16px;border-bottom:1px solid #eee;
       position:sticky;top:53px;background:#fff;z-index:10}
.qhead img{width:150px;height:150px;object-fit:contain;background:#fafafa;
           border:1px solid #eee;border-radius:8px}
.qhead .noimg{width:150px;height:150px;display:flex;align-items:center;
              justify-content:center;background:#fafafa;border:1px dashed #ccc;
              border-radius:8px;color:#888;font-size:12px;text-align:center;padding:8px}
.qspec{font-size:19px;font-weight:600}
.qattrs{color:#555;font-size:13px;margin-top:4px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));
      gap:14px;padding:16px}
.card{border:1px solid #e2e2e2;border-radius:9px;padding:10px;background:#fff}
.card.g1{border-color:#e0a700;background:#fffdf3}
.card.g2{border-color:#2a8c3f;background:#f3fbf4}
.card img{width:100%;height:180px;object-fit:contain;background:#fafafa;border-radius:6px}
.card .noimg{width:100%;height:180px;display:flex;align-items:center;
             justify-content:center;background:#fafafa;color:#aaa;font-size:12px}
.card .t{font-size:12px;line-height:1.35;margin:8px 0 4px;height:3.2em;overflow:hidden}
.card .p{font-size:12px;color:#666;margin-bottom:8px}
.grades{display:flex;gap:5px}
.grades label{flex:1;text-align:center;font-size:12px;padding:6px 0;border:1px solid #ccc;
              border-radius:6px;cursor:pointer;user-select:none;background:#fff}
.grades input{display:none}
.grades input:checked+span{font-weight:700}
.grades label:has(input:checked){background:#1a1a1a;color:#fff;border-color:#1a1a1a}
.card a{font-size:11px;color:#666}
#out{width:calc(100% - 40px);margin:0 20px 40px;height:180px;font-family:ui-monospace,
     monospace;font-size:12px;padding:10px;border:1px solid #ccc;border-radius:8px}
@media (prefers-color-scheme:dark){
  body{background:#141416;color:#eee}
  header,section.query,.qhead,.card{background:#1d1d20;border-color:#33343a}
  .card img,.card .noimg,.qhead img,.qhead .noimg{background:#26262a}
  .rubric{background:#2a2413;border-color:#5a4c1e}
  button{background:#26262a;color:#eee;border-color:#44454c}
  button.primary{background:#eee;color:#111}
  .grades label{background:#26262a;border-color:#44454c}
  .card.g1{background:#2a2413;border-color:#7a6a24}
  .card.g2{background:#16281a;border-color:#2f6f3c}
  #out{background:#1d1d20;color:#eee;border-color:#33343a}
}
"""

PAGE_JS = """
const DATA = __DATA__;
function collect(){
  const out = {};
  for (const q of DATA) {
    const known = [], related = [], irrelevant = [];
    for (const c of q.candidates) {
      const el = document.querySelector(
        `input[name="q${q.query_id}_${CSS.escape(c.url)}"]:checked`);
      // Every card starts at "wrong" (see below), so anything not marked
      // close/exact was shown and judged irrelevant. Kept so the benchmark can
      // tell "judged irrelevant" apart from "never looked at".
      const g = el ? el.value : "0";
      if (g === "2") known.push(c.url);
      else if (g === "1") related.push(c.url);
      else irrelevant.push(c.url);
    }
    out[q.query_id] = {known_product_urls: known, related_product_urls: related,
                       judged_irrelevant_urls: irrelevant};
  }
  return out;
}
function refresh(){
  let graded = 0, total = 0, hits = 0;
  for (const q of DATA) {
    for (const c of q.candidates) {
      total++;
      const el = document.querySelector(
        `input[name="q${q.query_id}_${CSS.escape(c.url)}"]:checked`);
      if (el) { graded++; if (el.value !== "0") hits++; }
      const card = document.getElementById("card_" + q.query_id + "_" + c.idx);
      card.className = "card" + (el && el.value !== "0" ? " g" + el.value : "");
    }
  }
  document.getElementById("count").textContent =
    `${graded}/${total} graded · ${hits} marked relevant`;
  document.getElementById("out").value = JSON.stringify(collect(), null, 2);
}
document.addEventListener("change", e => { if (e.target.name) refresh(); });
document.getElementById("copy").onclick = async () => {
  const ta = document.getElementById("out");
  ta.select();
  try { await navigator.clipboard.writeText(ta.value); }
  catch (_) { document.execCommand("copy"); }
  const b = document.getElementById("copy");
  b.textContent = "Copied";
  setTimeout(() => b.textContent = "Copy JSON", 1400);
};
document.getElementById("save").onclick = () => {
  const blob = new Blob([document.getElementById("out").value],
                        {type: "application/json"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "labels.json";
  a.click();
};
// Everything starts at 0 ("wrong"), because most candidates are. You only click
// the ones that are actually relevant, which is a handful per query.
for (const q of DATA)
  for (const c of q.candidates)
    document.querySelector(
      `input[name="q${q.query_id}_${CSS.escape(c.url)}"][value="0"]`).checked = true;
refresh();
"""


def render(blocks):
    def card(qid, c):
        img = (f'<img src="{c["thumb"]}" alt="" loading="lazy">' if c["thumb"]
               else '<div class="noimg">no image</div>')
        name = f'q{qid}_{c["url"]}'
        radios = "".join(
            f'<label><input type="radio" name="{html.escape(name)}" value="{v}">'
            f'<span>{lbl}</span></label>'
            for v, lbl in (("0", "wrong"), ("1", "close"), ("2", "exact")))
        price = f'₹{int(c["price"])}' if c.get("price") else "no price"
        return (f'<div class="card" id="card_{qid}_{c["idx"]}">{img}'
                f'<div class="t">{html.escape(c["title"])}</div>'
                f'<div class="p">{price}</div>'
                f'<div class="grades">{radios}</div>'
                f'<a href="{html.escape(c["url"])}" target="_blank" '
                f'rel="noreferrer">open listing &rarr;</a></div>')

    sections = []
    for b in blocks:
        for i, c in enumerate(b["candidates"]):
            c["idx"] = i
        qimg = (f'<img src="{b["query_thumb"]}" alt="">' if b["query_thumb"]
                else '<div class="noimg">text-only query<br>(no photo)</div>')
        attrs = ", ".join(f"{k}: {v}" for k, v in b["attrs"].items()) or "no extra attributes"
        sections.append(
            f'<section class="query"><div class="qhead">{qimg}<div>'
            f'<div class="qspec">Q{b["query_id"]} — {html.escape(b["spec"])}</div>'
            f'<div class="qattrs">{html.escape(attrs)}</div>'
            f'<div class="qattrs">{len(b["candidates"])} of {b["pool_size"]} '
            f'pooled candidates shown</div></div></div>'
            f'<div class="grid">'
            + "".join(card(b["query_id"], c) for c in b["candidates"])
            + '</div></section>')

    slim = [{"query_id": b["query_id"],
             "candidates": [{"url": c["url"], "idx": c["idx"]} for c in b["candidates"]]}
            for b in blocks]

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Label the benchmark set</title><style>{PAGE_CSS}</style></head><body>
<header>
  <h1>Ground truth labelling</h1>
  <span class="count" id="count"></span>
  <span style="flex:1"></span>
  <button id="copy">Copy JSON</button>
  <button id="save" class="primary">Download labels.json</button>
</header>

<div class="rubric">
  <div><b>exact</b> — this IS the item in the photo / description. Same garment.</div>
  <div><b>close</b> — right category and colour family, but differs on something
       stated (pattern, sleeve, fit). A shopper would call it "similar".</div>
  <div><b>wrong</b> — different garment, different colour, or unusable listing.
       This is the default; leave it alone.</div>
  <div style="margin-top:8px;color:#666;font-size:13px">
       Judge against the spec on the left, not against whether the product is nice.
       Candidate order is shuffled and system scores are hidden on purpose — go
       with first instinct and don't revisit.</div>
</div>

{''.join(sections)}

<textarea id="out" readonly spellcheck="false"></textarea>
<script>{PAGE_JS.replace('__DATA__', json.dumps(slim))}</script>
</body></html>"""


# --------------------------------------------------------------------------- #
# Apply
# --------------------------------------------------------------------------- #

def _union(*url_lists, exclude=()):
    """Normalised, de-duplicated URLs in first-seen order (old labels first,
    so the query file's diff stays readable), minus anything in `exclude`."""
    out = []
    for urls in url_lists:
        for u in urls or []:
            key = _norm_url(u)
            if u and key not in exclude and key not in out:
                out.append(key)
    return out


def merge_labels(q, entry):
    """One query + its labels.json entry -> the query with labels merged in.

    Pure: returns a new dict, `q` is not modified. A later pass can only ADD
    labels or upgrade them (irrelevant -> related -> known); a positive label is
    never removed by a later pass. To downgrade a label, edit the query JSON by
    hand. No entry -> the query is returned unchanged.
    """
    if not entry:
        return dict(q)
    known = _union(q.get("known_product_urls"), entry.get("known_product_urls"))
    related = _union(q.get("related_product_urls"), entry.get("related_product_urls"),
                     exclude=set(known))
    irrelevant = _union(q.get("judged_irrelevant_urls"),
                        entry.get("judged_irrelevant_urls"),
                        exclude=set(known) | set(related))
    return {**q, "known_product_urls": known, "related_product_urls": related,
            "judged_irrelevant_urls": irrelevant}


def apply_labels(path, queries_path=TEST_QUERIES):
    """Merge a labels.json into the query file the page was built from."""
    with open(path) as f:
        labels = json.load(f)
    with open(queries_path) as f:
        queries = json.load(f)

    touched = exact = related = irrelevant = 0
    for i, q in enumerate(queries):
        entry = labels.get(str(q["query_id"])) or labels.get(q["query_id"])
        if not entry:
            continue
        queries[i] = merge_labels(q, entry)
        exact += len(entry.get("known_product_urls", []))
        related += len(entry.get("related_product_urls", []))
        irrelevant += len(entry.get("judged_irrelevant_urls", []))
        touched += 1

    with open(queries_path, "w") as f:
        json.dump(queries, f, indent=2)
        f.write("\n")

    labelled = sum(1 for q in queries
                   if q.get("known_product_urls") or q.get("related_product_urls"))
    print(f"Applied labels to {touched} quer{'y' if touched == 1 else 'ies'} "
          f"in {queries_path}: {exact} exact + {related} close + "
          f"{irrelevant} judged irrelevant (merged with earlier labels).")
    print(f"{labelled}/{len(queries)} queries now have ground truth.")
    if labelled < len(queries):
        print("Queries with NO relevant candidate found are still meaningful — they "
              "score 0 and correctly count against recall.")
    print("\nNext: run the benchmark to get verified metrics.")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=18,
                    help="candidates to show per query (default 18)")
    ap.add_argument("--query-id", type=int, action="append",
                    help="limit to these query ids (repeatable)")
    ap.add_argument("--apply", metavar="LABELS_JSON",
                    help="merge a downloaded labels.json into the --queries file")
    ap.add_argument("--queries", metavar="PATH", default=TEST_QUERIES,
                    help="query file to label and to --apply into "
                         "(default benchmark/test_queries.json)")
    ap.add_argument("--strategy", choices=("ladder", "agent"), default="ladder",
                    help="retrieval policy whose pool is shown (default ladder)")
    args = ap.parse_args()

    if args.apply:
        apply_labels(args.apply, args.queries)
        return

    with open(args.queries) as f:
        queries = json.load(f)
    if args.query_id:
        queries = [q for q in queries if q["query_id"] in set(args.query_id)]

    print(f"Collecting candidates for {len(queries)} quer"
          f"{'y' if len(queries) == 1 else 'ies'} "
          f"(real scraping — a few minutes)...\n")

    blocks = []
    for i, q in enumerate(queries, 1):
        spec = f"{q.get('color','')} {q.get('category','')}".strip()
        print(f"[{i}/{len(queries)}] Q{q['query_id']} {spec} ...", flush=True)
        try:
            block = await collect(q, args.top, args.strategy)
        except Exception as e:
            print(f"    FAILED: {e}")
            continue
        if not block["candidates"]:
            print(f"    no new candidates ({block['already_judged']} already "
                  f"judged) — skipping")
            continue
        print(f"    {len(block['candidates'])} shown of {block['pool_size']} pooled "
              f"({block['already_judged']} already judged)")
        blocks.append(block)

    if not blocks:
        print("\nNothing collected; nothing to label.")
        return

    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(render(blocks))

    total = sum(len(b["candidates"]) for b in blocks)
    size_mb = os.path.getsize(OUT_HTML) / 1e6
    print(f"\nWrote {OUT_HTML}  ({size_mb:.1f} MB, {total} candidates)")
    print(f"\n  open {OUT_HTML}")
    print("\nGrade, click 'Download labels.json', then:")
    queries_flag = "" if args.queries == TEST_QUERIES else f" --queries {args.queries}"
    print("  ./venv/bin/python backend/scripts/label_ui.py"
          f"{queries_flag} --apply ~/Downloads/labels.json")


if __name__ == "__main__":
    # Here, not at import time, so importing this module (e.g. from tests) has
    # no side effects on logging.
    try:
        from app.core.logging_config import configure_logging
        configure_logging(level="WARNING")
    except Exception:
        pass
    asyncio.run(main())
