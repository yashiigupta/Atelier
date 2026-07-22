"""
Durable cache for VLM verification verdicts.

WHY THIS EXISTS

The expensive half of the ranking cascade is `worker.vlm_verify` — one
multimodal request per round that scores the top-K candidates. Three problems
followed from it being uncached:

  1. The free tier allows ~20 requests/day. Any evaluation that needs verdicts
     over a large candidate pool (e.g. sweeping verify-top-K to find where
     retention plateaus) needs hundreds. Uncached, the quota is a hard wall.
     Cached, the quota becomes a BUDGET THAT ACCUMULATES: 20/day for a week is
     140 real verdicts, and re-running an evaluation costs nothing.
  2. Metrics were not reproducible. Re-running the benchmark re-rolled every
     verdict, so an unrelated change (a latency fix, say) moved the relevance
     numbers and there was no way to tell which change did it.
  3. Verdicts were not auditable. Nothing recorded what the model was actually
     shown, so a suspicious score could not be traced back to its input.

WHAT THE KEY COVERS — this is the whole correctness argument

A verdict is only reusable if the model would see byte-identical input. The
scores are produced by a BATCHED call: the prompt names every product in the
group and asks for relative judgements, so a product's score depends on which
other products it was scored alongside. Keying on (crop, product) alone would
therefore be wrong — it would serve a score produced in one comparison context
as if it belonged to another.

So the key is a hash of the ENTIRE model input:

    model_id + formatted prompt text + crop bytes + ordered product image bytes

Nothing else can affect the response, and every one of those is captured. Two
consequences worth stating plainly:

  * Product IMAGE BYTES are hashed, not URLs. A marketplace that reuses a URL
    for a different photo gets a fresh verdict instead of a stale one.
  * The prompt text is hashed in full, so the query's declared category/colour
    and the product titles are covered, and editing the prompt template
    invalidates every old entry automatically. There is no hand-maintained
    version constant to forget to bump — that failure mode (a stamp that drifts
    from the thing it stamps) has already cost this project two silent bugs.

Lookups are ALL-OR-NOTHING per group: a partial hit still needs the API call,
and that call would have a different group composition and therefore a
different key. Set FSA_VLM_VERIFY_CHUNK=1 to verify one product per request —
each key then covers exactly one product, which makes every verdict
individually reusable. That is the mode to use for evaluation sweeps; the
default single-batch mode stays the production path because it is one round
trip instead of K.

WHAT THIS DOES NOT DO — the honest limitation

A cached verdict is only reachable if retrieval produces the same candidates
again. Against live marketplaces it usually will not: a re-run scrapes fresh
listings, so the group differs and the key differs. That is correct behaviour,
not a miss to be optimised away — but it means the cache does NOT make an
end-to-end benchmark re-run free.

Where it does pay off is exactly where it was needed: an evaluation over a FIXED
candidate pool. Freeze the pool (dump the products once, replay them), set
FSA_VLM_VERIFY_CHUNK=1, and every verdict becomes a permanent, reusable,
individually-keyed fact. That is the mode a verify-top-K sweep runs in, and the
reason a 20-request/day quota stops being a blocker.

STORAGE

Append-only JSONL at data/verdict_cache.jsonl (gitignored). Append-only because
it doubles as the audit log: you can read exactly which inputs produced which
score and when. A corrupt or unreadable line is skipped with a warning — a bad
cache line must never take a search down.

ENV
    FSA_VERDICT_CACHE=0          disable entirely (no reads, no writes)
    FSA_VERDICT_CACHE_PATH=...   override the file location
"""

import hashlib
import json
import os
import time
from typing import Dict, Iterable, List, Optional, Sequence

from app.core.logging_config import get_logger
from app.core.paths import DATA_DIR

log = get_logger(__name__)

# Bumped only if the RECORD SHAPE changes. It is not a prompt version — prompt
# changes are covered by the key itself.
RECORD_VERSION = 1

_DISABLED_VALUES = {"0", "false", "off", "no"}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def default_cache_path() -> str:
    return (os.environ.get("FSA_VERDICT_CACHE_PATH")
            or os.path.join(DATA_DIR, "verdict_cache.jsonl"))


def cache_enabled() -> bool:
    return (os.environ.get("FSA_VERDICT_CACHE", "1") or "1").strip().lower() \
        not in _DISABLED_VALUES


def request_key(*, model: str, prompt: str, crop_bytes: bytes,
                image_bytes: Sequence[bytes]) -> str:
    """Hash of everything the model will see, in order.

    Image bytes are hashed individually and joined rather than concatenated and
    hashed as one blob: concatenation is ambiguous (two images split differently
    can produce the same byte stream), so it would let two different groups
    collide onto one key."""
    parts = [
        f"m={model or ''}",
        f"p={_sha((prompt or '').encode('utf-8'))}",
        f"c={_sha(crop_bytes or b'')}",
        "i=" + ",".join(_sha(b or b"") for b in image_bytes),
    ]
    return _sha("\n".join(parts).encode("utf-8"))


class VerdictCache:
    """Read-through, append-only store of {(request_key, product_url): score}."""

    def __init__(self, path: Optional[str] = None, enabled: Optional[bool] = None):
        self.path = path or default_cache_path()
        self.enabled = cache_enabled() if enabled is None else bool(enabled)
        self._entries: Optional[Dict[tuple, float]] = None
        self.hits = 0
        self.misses = 0
        self.writes = 0

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #

    def _load(self) -> Dict[tuple, float]:
        if self._entries is not None:
            return self._entries

        entries: Dict[tuple, float] = {}
        if not self.enabled:
            self._entries = entries
            return entries

        skipped = 0
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        if rec.get("v") != RECORD_VERSION:
                            skipped += 1
                            continue
                        key, url, score = rec["key"], rec["url"], float(rec["score"])
                    except Exception:
                        skipped += 1
                        continue
                    # Later lines win: the file is append-only, so a re-verified
                    # input should read as its most recent verdict.
                    entries[(key, url)] = score
        except FileNotFoundError:
            log.debug(f"VerdictCache: no cache file at {self.path} yet (first run).")
        except OSError as e:
            log.warning(f"VerdictCache: cannot read {self.path} ({e}); "
                        f"continuing without cached verdicts.")

        if skipped:
            log.warning(f"VerdictCache: skipped {skipped} unreadable/outdated "
                        f"line(s) in {self.path}.")
        if entries:
            log.info(f"VerdictCache: loaded {len(entries)} cached verdict(s) "
                     f"from {self.path}.")
        self._entries = entries
        return entries

    # ------------------------------------------------------------------ #
    # Read / write
    # ------------------------------------------------------------------ #

    def get(self, key: str, urls: Iterable[str]) -> Optional[Dict[str, float]]:
        """All scores for this group, or None if ANY is missing.

        All-or-nothing on purpose: a batched verdict is only valid for the group
        it was produced in, so there is no such thing as reusing half of one."""
        urls = list(urls)
        if not self.enabled or not urls:
            return None
        entries = self._load()
        out: Dict[str, float] = {}
        for url in urls:
            if (key, url) not in entries:
                self.misses += len(urls)
                return None
            out[url] = entries[(key, url)]
        self.hits += len(out)
        return out

    def put(self, key: str, scores: Dict[str, float],
            meta: Optional[dict] = None) -> int:
        """Append one record per product. Returns how many were written.

        A write failure is logged and swallowed: losing a cache entry is a cost,
        losing the search that produced it is a bug."""
        if not self.enabled or not scores:
            return 0

        entries = self._load()
        meta = meta or {}
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        lines: List[str] = []
        for url, score in scores.items():
            rec = {
                "v": RECORD_VERSION,
                "ts": stamp,
                "key": key,
                "url": url,
                "score": round(float(score), 4),
                # Audit trail only — never key material. Enough to answer "what
                # produced this number?" by reading the file.
                **{k: meta[k] for k in ("model", "crop", "image", "group_size",
                                        "prompt_sha", "query")
                   if k in meta},
            }
            lines.append(json.dumps(rec, ensure_ascii=False))

        try:
            parent = os.path.dirname(self.path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
                fh.flush()
        except OSError as e:
            log.warning(f"VerdictCache: failed to write {len(lines)} verdict(s) "
                        f"to {self.path} ({e}); they will be recomputed.")
            return 0

        for url, score in scores.items():
            entries[(key, url)] = float(score)
        self.writes += len(lines)
        return len(lines)

    # ------------------------------------------------------------------ #

    def stats(self) -> dict:
        return {
            "enabled": self.enabled,
            "path": self.path,
            "entries": len(self._load()),
            "hits": self.hits,
            "misses": self.misses,
            "writes": self.writes,
        }


# --------------------------------------------------------------------------- #
# Process-wide singleton
# --------------------------------------------------------------------------- #

_cache: Optional[VerdictCache] = None


def get_verdict_cache() -> VerdictCache:
    global _cache
    if _cache is None:
        _cache = VerdictCache()
    return _cache


def reset_verdict_cache() -> None:
    """Drop the singleton so a changed path/enabled flag takes effect. Used by
    tests and by scripts that point the cache at a scratch file."""
    global _cache
    _cache = None
