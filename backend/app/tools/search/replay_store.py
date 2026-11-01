"""
Record / replay store for marketplace scrapes and product images.

WHY THIS EXISTS

Every benchmark run scrapes six marketplaces live. Listings change hour to hour,
so two runs of the same code see different candidate pools and produce
different numbers. That makes a result impossible to reproduce and a change
impossible to measure: did the score move because of the code, or because Myntra
re-ordered its search page overnight?

Replay mode removes the drift. Record once, then every later run sees exactly
the same scraped products and the same product photos, byte for byte.

MODES (FSA_REPLAY, read on every call)

    off     (default) live scraping, nothing stored
    record  serve what is already stored; scrape and store anything missing.
            Re-running a record session therefore resumes it instead of
            re-recording (and re-drifting) what it already has. A stored EMPTY
            result counts as missing and is scraped again: the scrapers return
            [] when they are blocked or rate-limited, so the worker cannot tell
            "this site had nothing" from "this site refused us", and a blocked
            scrape must not be frozen forever.
    replay  serve only what is stored (a stored empty result is served as
            []). A miss returns [] / None and NEVER goes to the network, so a
            replayed run is fully offline. Scrape misses are counted in
            worker.replay_misses so an incomplete recording is visible instead
            of silently lowering the score. One miss = one (marketplace, query)
            pair, so an unrecorded ladder round adds about six. Image misses are
            not counted: an image that failed to download during recording is a
            miss either way.

Concurrent garments in a record run may scrape the same (marketplace, query)
twice and append two lines; the later one wins. That is harmless — the record
run only builds the recording, the replay run is the measurement.

WHAT THE KEY COVERS

A scrape is keyed on (marketplace, normalized query). That is the whole input:
the scrapers' search() also receives category and colour, but none of them use
those arguments, so the query text alone decides what comes back. Queries are
normalized (lower-case, whitespace collapsed) the same way the worker's own
search de-duplication is, so "Brown  Top" and "brown top" are one search.

An image is keyed on the sha256 of its URL.

STORAGE

    <dir>/scrapes.jsonl         append-only, one search result per line
    <dir>/images/<sha256>.bin   one file per product photo

<dir> is FSA_REPLAY_DIR or data/replay (gitignored). Append-only for the same
reason as the verdict cache: the file doubles as a record of what was scraped
and when. A later line for the same key wins. A corrupt line is skipped with a
warning, and every write failure is logged and swallowed — a broken recording
must never take a search down.
"""

import hashlib
import json
import os
import time
from typing import Dict, List, Optional

from app.core.logging_config import get_logger
from app.core.paths import DATA_DIR
from app.schemas.fashion import Product

log = get_logger(__name__)

RECORD_VERSION = 1
VALID_MODES = ("off", "record", "replay")

_warned_modes: set = set()


def replay_mode() -> str:
    """Current mode. Unknown values fall back to "off" (warned once each)."""
    raw = (os.environ.get("FSA_REPLAY") or "off").strip().lower()
    if raw in VALID_MODES:
        return raw
    if raw not in _warned_modes:
        _warned_modes.add(raw)
        log.warning(f"ReplayStore: unknown FSA_REPLAY={raw!r}; using 'off'. "
                    f"Valid values: {', '.join(VALID_MODES)}.")
    return "off"


def replay_dir() -> str:
    return os.environ.get("FSA_REPLAY_DIR") or os.path.join(DATA_DIR, "replay")


def normalize_query(query: str) -> str:
    return " ".join((query or "").lower().split())


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ReplayStore:
    """Stored scrape results {(marketplace, query): [product dict]} plus images."""

    def __init__(self, root: Optional[str] = None):
        self.root = root or replay_dir()
        self.scrapes_path = os.path.join(self.root, "scrapes.jsonl")
        self.images_dir = os.path.join(self.root, "images")
        self._entries: Optional[Dict[tuple, List[dict]]] = None

    # ------------------------------------------------------------------ #
    # Scrapes
    # ------------------------------------------------------------------ #

    def _load(self) -> Dict[tuple, List[dict]]:
        if self._entries is not None:
            return self._entries

        entries: Dict[tuple, List[dict]] = {}
        skipped = 0
        try:
            with open(self.scrapes_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        if rec.get("v") != RECORD_VERSION:
                            skipped += 1
                            continue
                        key = (rec["marketplace"], normalize_query(rec["query"]))
                        # Validate now, so a bad product skips its line here
                        # instead of raising later inside a search.
                        products = [Product(**p).model_dump() for p in rec["products"]]
                    except Exception:
                        skipped += 1
                        continue
                    entries[key] = products  # later lines win
        except FileNotFoundError:
            log.debug(f"ReplayStore: no recording at {self.scrapes_path} yet.")
        except OSError as e:
            log.warning(f"ReplayStore: cannot read {self.scrapes_path} ({e}); "
                        f"continuing with no recorded scrapes.")

        if skipped:
            log.warning(f"ReplayStore: skipped {skipped} unreadable line(s) "
                        f"in {self.scrapes_path}.")
        self._entries = entries
        return entries

    def get_products(self, marketplace: str, query: str) -> Optional[List[Product]]:
        """Fresh Product objects for a stored search, [] if the stored result
        was empty, None if this search was never stored."""
        stored = self._load().get((marketplace, normalize_query(query)))
        if stored is None:
            return None
        # New objects every call, so a caller that edits a product cannot change
        # what the store serves to the next search.
        return [Product(**p) for p in stored]

    def put_products(self, marketplace: str, query: str,
                     products: List[Product]) -> bool:
        entries = self._load()
        dumped = [p.model_dump() for p in products]
        rec = {
            "v": RECORD_VERSION,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "marketplace": marketplace,
            "query": query,
            "products": dumped,
        }
        try:
            os.makedirs(self.root, exist_ok=True)
            with open(self.scrapes_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception as e:
            log.warning(f"ReplayStore: failed to record {marketplace} '{query}' ({e}).")
            return False
        entries[(marketplace, normalize_query(query))] = dumped
        return True

    # ------------------------------------------------------------------ #
    # Images
    # ------------------------------------------------------------------ #

    def _image_path(self, url: str) -> str:
        return os.path.join(self.images_dir, _sha(url.encode("utf-8")) + ".bin")

    def get_image(self, url: str) -> Optional[bytes]:
        try:
            with open(self._image_path(url), "rb") as fh:
                return fh.read()
        except FileNotFoundError:
            return None
        except Exception as e:
            log.warning(f"ReplayStore: cannot read stored image for {url} ({e}).")
            return None

    def put_image(self, url: str, data: bytes) -> bool:
        if not data:
            return False
        path = self._image_path(url)
        tmp = f"{path}.{os.getpid()}.tmp"
        try:
            os.makedirs(self.images_dir, exist_ok=True)
            # Write-then-rename: a crash mid-write leaves a stray .tmp file,
            # never a truncated image that replays as a valid one.
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, path)
        except Exception as e:
            log.warning(f"ReplayStore: failed to store image for {url} ({e}).")
            return False
        return True

    # ------------------------------------------------------------------ #

    def stats(self) -> dict:
        """What a benchmark result should record so a replayed run can be tied
        to the exact recording it used (scrapes_sha256)."""
        try:
            with open(self.scrapes_path, "rb") as fh:
                scrapes_sha256 = _sha(fh.read())
        except OSError:
            scrapes_sha256 = None
        return {
            "mode": replay_mode(),
            "dir": self.root,
            "scrapes_sha256": scrapes_sha256,
        }


# --------------------------------------------------------------------------- #
# Process-wide singleton
# --------------------------------------------------------------------------- #

_store: Optional[ReplayStore] = None


def get_replay_store() -> ReplayStore:
    global _store
    if _store is None:
        _store = ReplayStore()
    return _store


def reset_replay_store() -> None:
    """Drop the singleton so a changed FSA_REPLAY_DIR takes effect (tests,
    scripts pointing at a scratch recording). The mode needs no reset: it is
    read from the environment on every call."""
    global _store
    _store = None
