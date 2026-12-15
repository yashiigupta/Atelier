"""Record real searches from a running Atelier server for the static demo.

Start the server first (uvicorn on port 8000), then, from the repo root:

    venv/bin/python demo/record_demo.py demo/samples/look1.jpg demo/samples/look2.jpg

For each photo this saves what the server sent back: the garment detection, the
streamed search events (with their timing), and the assistant's answers to the
four suggestion chips (plus the follow-up search when a chip reruns the search).
demo/demo.js replays these files in the browser, so the demo needs no server.
"""
import argparse
import json
import mimetypes
import shutil
import time
from datetime import datetime
from pathlib import Path

import httpx

DEMO_DIR = Path(__file__).resolve().parent
OUT_DIR = DEMO_DIR / "recordings"
SAMPLES_DIR = DEMO_DIR / "samples"
# Must match REFINE_CHIPS in frontend/app.js: the demo answers only these.
CHIPS = ["Under ₹1000", "In blue", "Only Myntra", "Why is #1 first?"]
OPTIONAL_FIELDS = ("fabric", "pattern", "fit", "sleeve", "length", "neckline")


def upload(image):
    return {"image": (image.name, image.read_bytes(), mimetypes.guess_type(image.name)[0] or "image/jpeg")}


def search_items(detected):
    """The items the frontend sends to /api/search/stream after auto-detect.
    Ids are 1..n in detection order, the same ids the browser gives them."""
    items = []
    for i, it in enumerate(detected, start=1):
        item = {"id": i, "category": it.get("category") or "", "color": it.get("color") or "",
                "gender": it.get("gender") or "Women", "keywords": None, "confidence": 1.0,
                "bounding_box": it.get("bounding_box")}
        for key in OPTIONAL_FIELDS:
            item[key] = it.get(key) or None
        items.append(item)
    return [it for it in items if it["category"].strip()]


def record_search(client, base, image, items, strategy, hint="", count=3):
    """Run one search and return its events as [milliseconds since start, event]."""
    data = {"threshold": "0.9", "items": json.dumps(items),
            "results_per_item": str(count), "strategy": strategy}
    if hint:
        data["hint"] = hint
    events, start = [], time.monotonic()
    with client.stream("POST", f"{base}/api/search/stream", data=data, files=upload(image)) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if line.startswith("data: "):
                events.append([int((time.monotonic() - start) * 1000), json.loads(line[6:])])
    return events


def shown_results(events):
    """item_id -> matches, as the browser keeps them after a search."""
    results = {}
    for _, evt in events:
        if evt.get("event") == "worker_finished":
            d = evt.get("data") or {}
            matches = d.get("matches") or ([d["match"]] if d.get("match") else [])
            if matches:
                results[str(d["item_id"])] = matches
    return results


def assistant_body(message, items, results):
    """The body askAssistant() in frontend/app.js sends for a chip click."""
    return {
        "message": message,
        "memory": {"max_price": None, "min_price": None, "marketplaces": [], "notes": "", "count": None},
        "items": [{"id": it["id"], "category": it["category"][:80], "color": it["color"][:80],
                   "fabric": it["fabric"], "pattern": it["pattern"], "keywords": None}
                  for it in items[:6]],
        "results": {item_id: [{
            "title": m["product"]["title"][:300], "brand": m["product"].get("brand"),
            "price": m["product"].get("price"), "marketplace": m["product"].get("marketplace"),
            "fars_score": m.get("fars_score"), "sub_scores": m.get("sub_scores"),
            "explanation": (m.get("explanation") or "")[:1000], "label": m.get("label"),
        } for m in matches[:5]] for item_id, matches in results.items()},
        "budget_hint": "",
    }


def rerun_search(client, base, image, items, action, strategy):
    """Mirror applyAssistantAction() for a 'rerun' action and record that search."""
    changed = {c.get("id"): c for c in action.get("items") or []}
    new_items = []
    for it in items:
        it = dict(it)
        for key, value in changed.get(it["id"], {}).items():
            if key != "id" and value is not None:
                it[key] = value
        new_items.append(it)
    only = action.get("item_ids") or []
    if only:
        new_items = [it for it in new_items if it["id"] in only]
    return record_search(client, base, image, new_items, strategy,
                         hint=action.get("budget_text") or "", count=action.get("count") or 3)


def get_json(client, url):
    try:
        resp = client.get(url)
        return resp.json() if resp.status_code == 200 else None
    except httpx.HTTPError:
        return None


def write_index():
    """List every recording, so the demo page knows which samples to offer."""
    index = []
    for path in sorted(OUT_DIR.glob("*.json")):
        if path.name in ("index.json", "site.json"):
            continue
        rec = json.loads(path.read_text())
        index.append({"file": path.name, "image": rec["image"], "label": rec["label"]})
    (OUT_DIR / "index.json").write_text(json.dumps(index, indent=1))
    return index


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="+", type=Path)
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--strategy", choices=["agent", "ladder"], default="agent")
    ap.add_argument("--no-chips", action="store_true", help="skip recording the suggestion chips")
    ap.add_argument("--pause", type=float, default=20,
                    help="seconds to wait between LLM-heavy calls (free-tier rate limits)")
    args = ap.parse_args()
    OUT_DIR.mkdir(exist_ok=True)
    SAMPLES_DIR.mkdir(exist_ok=True)

    with httpx.Client(timeout=httpx.Timeout(30, read=300)) as client:
        site = {"meta": get_json(client, f"{args.base}/api/meta"),
                "capabilities": get_json(client, f"{args.base}/api/vision/capabilities"),
                "benchmark": get_json(client, f"{args.base}/api/benchmark/results")}
        if site["meta"] is None:
            raise SystemExit(f"Can't reach the server at {args.base} — start it first.")
        (OUT_DIR / "site.json").write_text(json.dumps(site, indent=1))

        for photo in args.photos:
            image = SAMPLES_DIR / photo.name
            if photo.resolve() != image.resolve():
                shutil.copyfile(photo, image)
            print(f"\n== {image.name}")

            resp = client.post(f"{args.base}/api/vision/analyze",
                               files=upload(image))
            resp.raise_for_status()
            analyze = resp.json()
            items = search_items(analyze.get("items") or [])
            if not items:
                print("  no garments detected, skipping this photo")
                continue
            print("  detected:", ", ".join(it["category"] for it in items))

            events = record_search(client, args.base, image, items, args.strategy)
            results = shown_results(events)
            print(f"  search: {len(events)} events, results for {len(results)}/{len(items)} pieces")

            chips = {}
            for chip in ([] if args.no_chips or not results else CHIPS):
                time.sleep(args.pause)
                body = assistant_body(chip, items, results)
                reply = client.post(f"{args.base}/api/assistant", json=body)
                reply.raise_for_status()
                reply = reply.json()
                action = reply.get("action") or {}
                rerun = None
                if action.get("type") == "rerun":
                    time.sleep(args.pause)
                    rerun = rerun_search(client, args.base, image, items, action, args.strategy)
                chips[chip] = {"response": reply, "search": rerun}
                if action.get("type") == "filter":
                    # Ranks only fit the results they were picked from, so also keep
                    # the product links: the demo maps them onto whatever is on screen.
                    chips[chip]["keep_urls"] = {
                        item_id: [results[item_id][r - 1]["product"]["url"] for r in ranks
                                  if 1 <= r <= len(results.get(item_id, []))]
                        for item_id, ranks in (action.get("keep") or {}).items()}
                print(f"  chip {chip!r}: {action.get('type')}" + (f", follow-up search {len(rerun)} events" if rerun else ""))

            recording = {
                "image": image.name,
                "label": " + ".join(it["category"] for it in items),
                "recorded_at": datetime.now().isoformat(timespec="minutes"),
                "strategy": args.strategy,
                "analyze": analyze,
                "search": events,
                "chips": chips,
            }
            (OUT_DIR / f"{image.stem}.json").write_text(json.dumps(recording))
            time.sleep(args.pause)

    print(f"\nSaved. Recordings in the demo: {len(write_index())}")


if __name__ == "__main__":
    main()
