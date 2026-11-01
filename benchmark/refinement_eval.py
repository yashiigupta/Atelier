"""
Refinement-chat accuracy: 30 scripted chat requests against one fixed set of
results, each graded on the CONSTRAINT STATE it produces (memory, action type,
which pieces are re-searched with which fields) — never by an LLM judge.

From the repo root:
  PYTHONPATH=backend ./venv/bin/python -m benchmark.refinement_eval            # LLM
  PYTHONPATH=backend ./venv/bin/python -m benchmark.refinement_eval --rules    # baseline
Most cases make 2-3 LLM calls (at most 90 in all). On a 15-requests-per-minute
free tier add --delay 12 (about 6-7 minutes): a 429 opens the VLM breaker for at
least 60s, and the cases in that window fall back to rules (reported as a WARNING).
"""

import argparse
import asyncio
import json
import os
import re
import sys
from datetime import datetime
from typing import List, Optional

from app.core.config import get_openai_client, get_vlm_model
from app.core.provenance import code_fingerprint, git_commit
from app.planner import assistant as A

HERE = os.path.dirname(os.path.abspath(__file__))
CASES_PATH = os.path.join(HERE, "refinement_cases.json")
TARGET = 0.80


def load_cases(path: str = CASES_PATH):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["fixture"], data["cases"]


def build_request(fixture: dict, case: dict) -> A.AssistantRequest:
    return A.AssistantRequest.model_validate({
        "message": case["message"], "memory": case.get("memory", {}),
        "budget_hint": case.get("budget_hint", ""),
        "items": fixture["items"], "results": fixture["results"]})


# --- Grading. check() returns None on a pass, else a short reason.

def _matches(actual, want) -> bool:
    if want is None:
        return actual is None
    if isinstance(want, list):  # same members, any order, any case
        return isinstance(actual, list) and {str(x).lower() for x in actual} == {str(x).lower() for x in want}
    if isinstance(want, str):   # "mustard" matches "mustard yellow"
        return isinstance(actual, str) and want.lower() in actual.lower()
    return actual == want       # numbers: 1000 == 1000.0


def check(out: dict, key: str, want) -> Optional[str]:
    action = out["action"]
    is_rerun = action["type"] == "rerun"
    if key == "action":
        allowed = [want] if isinstance(want, str) else want
        ok, got = action["type"] in allowed, action["type"]
    elif key.startswith("memory."):
        got = out["memory"][key[len("memory."):]]
        ok = _matches(got, want)
    elif key == "rerun.item_ids":
        got = action.get("item_ids") if is_rerun else f"{action['type']} action"
        ok = is_rerun and _matches(got, want)
    elif key == "filter.keep":  # which ranks stay visible per piece, order-free
        got = action.get("keep") if action["type"] == "filter" else f"{action['type']} action"
        ok = action["type"] == "filter" and (
            {str(k): sorted(v) for k, v in got.items()} == {str(k): sorted(v) for k, v in want.items()})
    elif key == "reply_contains_any":
        if not isinstance(want, list):
            raise ValueError("reply_contains_any needs a list of words")
        got = out["reply"]
        ok = any(w.lower() in got.lower() for w in want)
    else:
        m = re.fullmatch(r"rerun\.items\[(\d+)\]\.(\w+)", key)
        if not m:
            raise ValueError(f"unknown expectation key {key!r}")
        if not is_rerun:
            ok, got = False, f"{action['type']} action"
        else:
            entry = next((it for it in action["items"] if it["id"] == int(m.group(1))), {})
            got = entry.get(m.group(2))
            ok = m.group(2) in entry and _matches(got, want)
    return None if ok else f"{key}: want {want}, got {got}"


def grade(out: dict, expect: dict) -> List[str]:
    results = (check(out, key, want) for key, want in expect.items())
    return [msg for msg in results if msg]


async def run_cases(fixture: dict, cases: list, rules: bool, delay: float = 0.0) -> list:
    rows = []
    for n, case in enumerate(cases):
        if n and delay:
            await asyncio.sleep(delay)
        req = build_request(fixture, case)
        out = A.rule_based(req) if rules else await A.run_assistant(req)
        failures = grade(out, case["expect"])
        rows.append({"id": case["id"], "tag": case["tag"], "message": case["message"],
                     "source": out["source"], "passed": not failures, "failures": failures,
                     "reply": out["reply"], "memory": out["memory"], "action": out["action"]})
    return rows


def summarise(rows: list) -> dict:
    def tally(field):
        counts = {}
        for r in rows:
            c = counts.setdefault(r[field], {"n": 0, "passed": 0})
            c["n"] += 1
            c["passed"] += r["passed"]
        return counts
    passed = sum(r["passed"] for r in rows)
    return {"total": len(rows), "passed": passed,
            "pass_rate": round(passed / len(rows), 3) if rows else 0.0,
            "by_source": tally("source"), "by_tag": tally("tag")}


def _counts(d: dict) -> str:
    return ", ".join(f"{k} {v['passed']}/{v['n']}" for k, v in d.items())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Refinement-chat accuracy on 30 scripted requests.")
    ap.add_argument("--rules", action="store_true", help="grade the deterministic rule fallback")
    ap.add_argument("--delay", type=float, default=0.0, metavar="SECONDS", help="pause between cases")
    args = ap.parse_args(argv)
    if not args.rules and get_openai_client() is None:
        sys.exit("No VLM configured (VLM_API_KEY); use --rules for the deterministic baseline.")

    fixture, cases = load_cases()
    rows = asyncio.run(run_cases(fixture, cases, args.rules, args.delay))
    for r in rows:
        why = f" -> {'; '.join(r['failures'])}" if r["failures"] else ""
        print(f"{'PASS' if r['passed'] else 'FAIL'} {r['id']} [{r['source']}] {r['message']}{why}")

    s = summarise(rows)
    print(f"\n{s['passed']}/{s['total']} passed ({s['pass_rate']:.1%}) — target >= {TARGET:.0%}")
    print("by source: " + _counts(s["by_source"]))
    print("by tag:    " + _counts(s["by_tag"]))
    if not args.rules:
        s["llm_fallbacks"] = s["by_source"].get("rules", {}).get("n", 0)
        if s["llm_fallbacks"]:
            print(f"WARNING: {s['llm_fallbacks']} cases fell back to rules; not a pure LLM score.")

    report = {"mode": "rules" if args.rules else "llm",
              "timestamp": datetime.now().astimezone().isoformat(),
              "model": None if args.rules else get_vlm_model(),
              "code_fingerprint": code_fingerprint(), "git_commit": git_commit(),
              "summary": s, "cases": rows}
    out_path = os.path.join(HERE, "refinement_results_rules.json" if args.rules
                            else "refinement_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
