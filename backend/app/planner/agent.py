"""
RetrievalAgent — a tool-calling search policy.

WHAT THIS REPLACES, AND WHY IT IS NOT A BOLT-ON
------------------------------------------------
`RetrievalWorker.build_query_variants()` is a hardcoded escalation policy. It
encodes real diagnoses — "an over-specific colour modifier acts as a hard filter
on marketplace search, so broaden to the base colour family", "sellers title
coordinated Indian sets as 'kurta pant dupatta set', so phrase it their way" —
as a fixed list of up to nine queries, applied in the same order regardless of
what actually came back.

That is its weakness. If round 1 returns 200 candidates that are all the wrong
GARMENT TYPE, the useful next move is to rephrase the category noun; the ladder
instead broadens the colour, because that is what step 4 always does. The policy
cannot see the failure it is responding to.

This agent moves that decision to inference time. Each step it observes what the
last round produced — how many candidates survived each gate, which attribute
sub-score is holding the best match back, and the titles the marketplaces
actually returned — and chooses the next action. The reasoning the author did
once, offline, is now done per query, against evidence.

WHAT MAKES IT A REAL AGENT (and not a prompt that returns a query string)
------------------------------------------------------------------------
  * Tools are declared as JSON Schema and passed as `tools=` to the model.
  * The model emits `tool_calls`; this module executes them and returns
    `role="tool"` results.
  * Conversation state accumulates across steps — the model sees its own prior
    actions and their outcomes, so it does not repeat a query that failed.
  * Control flow is genuinely model-driven: which tool, with which arguments,
    how many times, and when to stop are all the model's choices, bounded only
    by a budget.

DESIGN CONSTRAINTS
------------------
  * Strictly additive. If no VLM is configured, the provider does not support
    tool calling, or anything raises, we fall back to the ladder. The agent can
    never make the product worse than the baseline.
  * Hard budgets on steps, tool calls and wall-clock. An agent that can call a
    scraper in a loop is a way to spend real money and get rate-limited.
  * Scoring is untouched. The agent drives `worker.run_round()`, the same
    primitive the ladder drives, so a ladder-vs-agent A/B measures the POLICY
    and nothing else.
"""

import base64
import json
import time
from typing import Any, Dict, List, Optional

from app.core.config import get_openai_client, get_vlm_model
from app.core.logging_config import get_logger
from app.core.vlm_breaker import vlm_chat, vlm_ready
from app.planner.worker import MARKETPLACE_NAMES, RetrievalWorker
from app.schemas.fashion import ProductMatch

log = get_logger(__name__)

# --------------------------------------------------------------------------- #
# Budgets. An agent with a scraper tool is an unbounded spend risk, so these are
# hard stops rather than hints. Chosen against the ladder's own shape: it runs up
# to nine rounds, so an agent allowed six search calls is competing with less
# retrieval budget, not more — if it wins, it won on decisions.
# --------------------------------------------------------------------------- #
MAX_STEPS = 8              # model turns (each is one LLM call)
MAX_SEARCH_CALLS = 6       # actual retrieval rounds — the expensive resource
# Fallback wall-clock for the agent loop, used only when the planner does not
# supply a derived budget. The planner normally computes one from the REMAINING
# whole-search deadline: this was a fixed 100s under a 120s total search cap, so a
# multi-garment agent search was nearly always truncated by the outer deadline —
# and a truncated agent run is strictly worse than a completed ladder run.
AGENT_DEADLINE_S = 100.0
LLM_TIMEOUT_S = 25

# The critic (diagnose_top_matches): one vision call that says WHY the current
# best matches fail. The reason comes from a fixed list so code, not the model,
# decides the recommended next move.
CRITIC_REASONS = ("wrong_category", "wrong_colour", "wrong_pattern",
                  "crop_unclear", "hard_to_describe", "ok")
NEXT_ACTION = {
    "wrong_category": "search_marketplaces with a different category noun; try suggested_query",
    "wrong_colour": "search_marketplaces restating the colour (base family); try suggested_query",
    "wrong_pattern": "search_marketplaces naming the print/pattern; try suggested_query",
    "crop_unclear": "photo is unreliable: search_marketplaces with suggested_query, NOT search_by_image",
    "hard_to_describe": "search_by_image if not yet used, else search_marketplaces with suggested_query",
    "ok": "finish",
}
CRITIC_PROMPT = (
    "Image 0 is a photo of a garment a shopper wants (category: {category}, colour: {color}, pattern: {pattern}).\n"
    "{images}: the best marketplace matches found so far, but none has reached the target score yet:\n{listing}\n\n"
    "Pick the ONE main reason they fail:\n"
    "- wrong_category: a different type of garment\n"
    "- wrong_colour: right type, wrong colour\n"
    "- wrong_pattern: right type and colour, wrong print/pattern/embroidery\n"
    "- crop_unclear: Image 0 is cut off, blurry, or mostly background/another garment\n"
    "- hard_to_describe: a distinctive look the words above do not capture\n"
    "- ok: at least one product really is a close match\n"
    'Return ONLY JSON: {{"reason": "<one of the above>", "explanation": "<one short sentence>", '
    '"suggested_query": "<better search phrase, worded like a seller title>"}}'
)


def _image_part(img: bytes) -> Dict[str, Any]:
    """One image as an OpenAI-style content part (same format as worker._verify_call)."""
    b64 = base64.b64encode(img).decode("utf-8")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_marketplaces",
            "description": (
                "Run a text search across Indian fashion marketplaces and score every "
                "result against the shopper's item. Returns how many candidates survived "
                "each filter, which attributes the best match is failing on, and the "
                "titles that came back. Each call is expensive — make it count."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "The search phrase, worded the way a SELLER would title the "
                            "product. Include a gender word when relevant. Avoid rare "
                            "colour modifiers ('indigo', 'rust') as marketplace search "
                            "treats them as hard filters — prefer the base family."
                        ),
                    },
                    "marketplaces": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(MARKETPLACE_NAMES)},
                        "description": (
                            "Optional subset to search. Omit to search all. Narrow this "
                            "to re-query a site that produced good hits, or to skip ones "
                            "that returned nothing."
                        ),
                    },
                    "rationale": {
                        "type": "string",
                        "description": "One sentence: what you learned that motivated this query.",
                    },
                },
                "required": ["query", "rationale"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_by_image",
            "description": (
                "Reverse-image search the shopper's cropped photo against our own indexed "
                "product catalog. Finds visually similar products regardless of how their "
                "listings are worded — use this when text search keeps returning the wrong "
                "look, or when the garment is hard to describe. Only useful once; the index "
                "returns the same neighbours every time."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "rationale": {"type": "string", "description": "Why image search now."}
                },
                "required": ["rationale"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "diagnose_top_matches",
            "description": (
                "Ask a vision critic to compare the shopper's photo with the current top 3 "
                "matches and say WHY they don't match (wrong_category, wrong_colour, "
                "wrong_pattern, crop_unclear, hard_to_describe, ok). Returns the reason, a "
                "suggested seller-style query and the recommended next action. Does not "
                "search. Usable once."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "rationale": {"type": "string", "description": "Why diagnose now."}
                },
                "required": ["rationale"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": (
                "Stop searching and return the best match found. Call this when the best "
                "match is good enough, or when further queries are clearly not helping."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "Why you are stopping."}
                },
                "required": ["reason"],
            },
        },
    },
]


SYSTEM_PROMPT = """You are a retrieval policy for a fashion product search engine. \
Your job is to find the closest PURCHASABLE match on Indian marketplaces (Amazon, \
Myntra, Flipkart, Ajio, Meesho, Savana) for one garment a shopper wants.

You do not rank or score products — a separate pipeline does that and reports the \
result back to you. Your only job is deciding WHAT TO SEARCH NEXT, using the \
evidence from your previous searches.

How to read the observations:
- `dropped.wrong_category` high -> your query pulled the wrong product type. The \
seller side is reading your category noun differently. Rephrase it (e.g. "kurta \
set with dupatta" instead of "kurta", "co-ord set" instead of "matching set").
- `dropped.wrong_gender` high -> add or fix the gender word.
- `candidates_returned` near zero -> the query was too specific. Marketplace search \
treats unusual colour modifiers and long attribute strings as hard filters. Drop \
modifiers; use the base colour family.
- `new_after_dedupe` near zero -> this query found what an earlier one already did. \
It added nothing; change something meaningful, not just word order.
- `best_so_far.sub_scores.colour` at or near 0 -> you are finding the right SHAPE in \
the wrong colour. Restate or broaden the colour.
- `best_so_far.sub_scores.visual` low -> nothing that LOOKS like the shopper's photo \
is surfacing. Text search is the bottleneck: try `search_by_image`.
- `top_titles_this_round` -> what the marketplaces thought you asked for. This is \
your best clue for rewording.

Strategy:
- Start with how a seller would title the item, not how a shopper would describe it.
- Change ONE thing per query so you can tell what helped.
- You have a small budget. Do not burn it on near-identical rephrasings.
- If a search leaves the best match below target and the counts above don't explain \
why, call `diagnose_top_matches` once, then make ONE corrective move following its \
`next_action`.
- Call `finish` as soon as the score is good enough, or once queries stop helping. \
Stopping early is correct behaviour, not giving up."""


class RetrievalAgent:
    """Drives a RetrievalWorker's retrieval rounds via model-chosen tool calls."""

    def __init__(self, worker: RetrievalWorker, max_steps: int = MAX_STEPS,
                 max_search_calls: int = MAX_SEARCH_CALLS,
                 deadline_s: float = AGENT_DEADLINE_S):
        self.w = worker
        self.max_steps = max_steps
        self.max_search_calls = max_search_calls
        self.deadline_s = deadline_s
        self.search_calls = 0
        self.steps = 0
        self.image_search_used = False
        self.diagnosis_used = False
        self.trace: List[Dict[str, Any]] = []
        self._started = 0.0

    def _log_decision(self, event: str, **fields) -> None:
        """Append to the worker's decision trace (core/decision_trace.py).

        Separate from self.trace, which the UI and benchmark read. getattr so a
        stand-in worker without a trace still works."""
        tr = getattr(self.w, "decision_trace", None)
        if tr:
            tr.write(event, **fields)

    # ------------------------------------------------------------------ #

    def _budget_note(self) -> str:
        left = self.max_search_calls - self.search_calls
        elapsed = time.monotonic() - self._started
        return (f"Searches remaining: {left}. "
                f"Time remaining: {max(0, int(self.deadline_s - elapsed))}s.")

    def _out_of_budget(self) -> Optional[str]:
        """Why the loop should stop, or None to continue.

        Cancellation is checked here as well as the budgets because every agent
        step costs a billable LLM call: a client that closed its tab must stop
        the spend immediately, not at the next natural boundary."""
        if self.w.cancelled():
            return "client disconnected"
        if self.search_calls >= self.max_search_calls:
            return "search budget exhausted"
        if (time.monotonic() - self._started) >= self.deadline_s:
            return "time budget exhausted"
        return None

    def _initial_task(self) -> str:
        it = self.w.query_item
        attrs = {"category": it.category, "colour": it.color, "fabric": it.fabric,
                 "pattern": it.pattern, "fit": it.fit, "sleeve": it.sleeve,
                 "neckline": it.neckline, "length": it.length, "gender": it.gender}
        known = {k: v for k, v in attrs.items() if v}
        lines = [
            "Find this garment:",
            json.dumps(known, indent=2),
            "",
            f"A reference photo IS available for visual comparison: "
            f"{'yes' if self.w.crop_bytes else 'no — text only, so search_by_image is unavailable'}.",
            f"Target score: {int(self.w.confidence_threshold * 100)}%. "
            f"Anything at or above that is a success.",
        ]
        if self.w.price_constraint:
            lines.append(f"Budget constraint: {json.dumps(self.w.price_constraint)}")
        lines.append(self._budget_note())
        lines.append("")
        lines.append("Make your first search.")
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    # Tool execution
    # ------------------------------------------------------------------ #

    async def _do_search(self, args: Dict[str, Any]) -> Dict[str, Any]:
        query = (args.get("query") or "").strip()
        if not query:
            return {"error": "query was empty; supply a search phrase"}
        marketplaces = args.get("marketplaces") or None
        rationale = args.get("rationale") or ""

        self.search_calls += 1
        self.w.log(
            f"Agent step {self.steps}: searching '{query}'"
            + (f" on {', '.join(marketplaces)}" if marketplaces else "")
            + (f" — {rationale}" if rationale else ""),
            agent_step={
                "step": self.steps, "action": "search_marketplaces", "phase": "start",
                "query": query, "marketplaces": marketplaces, "rationale": rationale,
                "searches_used": self.search_calls,
                "searches_allowed": self.max_search_calls,
            },
        )

        outcome = await self.w.run_round(query, marketplaces=marketplaces)
        obs = outcome.as_observation(self.w.best_overall)
        obs["budget"] = self._budget_note()

        # The RESULT of the action — what the model will reason over next.
        self.w.log(
            f"Step {self.steps}: {outcome.scored} new candidates"
            + (f", best now {int(self.w.best_overall.fars_score * 100)}%"
               if self.w.best_overall else ""),
            agent_step={
                "step": self.steps, "action": "search_marketplaces", "phase": "result",
                "new_candidates": outcome.scored,
                "candidates_returned": outcome.raw_candidates,
                "dropped": {"wrong_category": outcome.dropped_category,
                            "wrong_gender": outcome.dropped_gender,
                            "already_seen": outcome.dropped_duplicate},
                "best_pct": int(self.w.best_overall.fars_score * 100)
                            if self.w.best_overall else 0,
                "sub_scores": ({"visual": self.w.best_overall.sub_scores.visual,
                                "colour": self.w.best_overall.sub_scores.color}
                               if self.w.best_overall else None),
            },
        )

        self.trace.append({"step": self.steps, "action": "search_marketplaces",
                           "query": query, "marketplaces": marketplaces,
                           "rationale": rationale,
                           "new_candidates": outcome.scored,
                           "best_pct": int(self.w.best_overall.fars_score * 100)
                                       if self.w.best_overall else 0})
        return obs

    async def _do_image_search(self, args: Dict[str, Any]) -> Dict[str, Any]:
        rationale = args.get("rationale") or ""
        if not self.w.crop_bytes:
            return {"error": "no reference photo for this item; use text search"}
        if self.image_search_used:
            return {"error": "already searched the image index; its neighbours don't change"}

        self.image_search_used = True
        self.search_calls += 1
        self.w.log(
            f"Agent step {self.steps}: reverse-image search over our catalog"
            + (f" — {rationale}" if rationale else ""),
            agent_step={
                "step": self.steps, "action": "search_by_image", "phase": "start",
                "rationale": rationale, "searches_used": self.search_calls,
                "searches_allowed": self.max_search_calls,
            },
        )

        # A zero-length query with index candidates: pure image-first retrieval.
        outcome = await self.w.run_round(self.w._query_text(),
                                         include_index_candidates=True)
        obs = outcome.as_observation(self.w.best_overall)
        obs["budget"] = self._budget_note()
        if not outcome.index_candidates:
            obs["note"] = ("The catalog index returned nothing — it may not be built, "
                           "or holds no similar products. Rely on text search.")

        self.trace.append({"step": self.steps, "action": "search_by_image",
                           "rationale": rationale,
                           "index_candidates": outcome.index_candidates,
                           "new_candidates": outcome.scored,
                           "best_pct": int(self.w.best_overall.fars_score * 100)
                                       if self.w.best_overall else 0})
        return obs

    async def _do_diagnose(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """The critic: one vision call that says WHY the top matches fail.

        It does not search, so it costs no search budget. It never raises: a
        failed critic is reported back and the agent decides from its observations."""
        if self.diagnosis_used:
            return {"error": "already diagnosed once; act on that diagnosis"}
        if not self.w.crop_bytes:
            return {"error": "no reference photo for this item; nothing to compare"}
        if not self.w.best_overall:
            return {"error": "no matches yet; search first"}
        # The critic call can take up to LLM_TIMEOUT_S; refuse (without using up
        # the one diagnosis) rather than run past the agent's deadline.
        if self.deadline_s - (time.monotonic() - self._started) < LLM_TIMEOUT_S:
            return {"error": "not enough time left to diagnose"}
        self.diagnosis_used = True
        entry = {"step": self.steps, "action": "diagnose_top_matches",
                 "rationale": args.get("rationale") or "",
                 "best_pct_before": int(self.w.best_overall.fars_score * 100)}

        # The current top 3. Their photos were downloaded for scoring, so these
        # are cache hits, not new downloads.
        top3 = sorted(self.w._scored_by_url.values(),
                      key=lambda m: m.fars_score, reverse=True)[:3]
        shown = []
        for m in top3:
            img = await self.w.fetch_image_bytes(m.product.image_url)
            if img:
                shown.append((m, img))
        if not shown:
            self.trace.append({**entry, "error": "could not load the match photos"})
            return {"error": "could not load the match photos; decide from the observations"}

        # No scores in the listing, so the critic gives its own opinion.
        it = self.w.query_item
        listing = "\n".join(f"Product {i}: {m.product.brand} - {m.product.title[:90]}"
                            for i, (m, _) in enumerate(shown, start=1))
        prompt = CRITIC_PROMPT.format(
            category=it.category, color=it.color or "unknown",
            pattern=it.pattern or "unknown", listing=listing,
            images="Image 1" if len(shown) == 1 else f"Images 1-{len(shown)}")
        content = [{"type": "text", "text": prompt}, _image_part(self.w.crop_bytes)]
        content += [_image_part(img) for _, img in shown]

        try:
            response = await vlm_chat(
                get_openai_client(),
                model=get_vlm_model(),
                messages=[{"role": "user", "content": content}],
                response_format={"type": "json_object"},
                temperature=0,
                timeout=LLM_TIMEOUT_S,
            )
            data = json.loads(response.choices[0].message.content)
            reason = str(data.get("reason", "")).strip().lower().replace("color", "colour")
            if reason not in CRITIC_REASONS:
                raise ValueError(f"unknown reason {reason!r}")
            verdict = {"reason": reason,
                       "explanation": str(data.get("explanation", "")).strip()[:200],
                       "suggested_query": str(data.get("suggested_query", "")).strip()[:100]}
        except Exception as e:
            log.warning(f"Critic failed: {e}")
            self.trace.append({**entry, "error": str(e)})
            return {"error": f"critic unavailable ({e}); decide from the observations"}

        # Code, not the model, maps the reason to the next move.
        next_action = NEXT_ACTION[reason]
        self.w.log(
            f"Agent step {self.steps}: critic says {reason} — {verdict['explanation']}",
            agent_step={"step": self.steps, "action": "diagnose_top_matches",
                        "phase": "result", "rationale": entry["rationale"], **verdict},
        )
        self.trace.append({**entry, **verdict, "next_action": next_action})
        return {**verdict, "next_action": next_action, "budget": self._budget_note()}

    # ------------------------------------------------------------------ #
    # The loop
    # ------------------------------------------------------------------ #

    async def run(self) -> Optional[ProductMatch]:
        """Model-driven retrieval. Returns the best match, or None if the agent
        could not run at all (caller should then fall back to the ladder)."""
        client = get_openai_client()
        if client is None:
            log.info("Agent unavailable: no VLM configured. Falling back to the ladder.")
            self._log_decision("agent_unavailable", reason="no VLM configured")
            return None

        # The agent's policy IS the model, so with the provider rate-limited there
        # is no agent to run — every step would burn seconds to be refused, then
        # fall back to the ladder anyway. Going there directly is the same outcome
        # without spending the retrieval budget to reach it.
        if not vlm_ready():
            log.info("Agent unavailable: VLM rate-limited. Falling back to the ladder.")
            self._log_decision("agent_unavailable", reason="VLM rate-limited")
            return None

        self._started = time.monotonic()
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": self._initial_task()},
        ]
        self.w.log(
            f"Agent planning the search for {self.w.query_item.category} "
            f"(budget: {self.max_search_calls} searches).",
            agent_step={"step": 0, "action": "plan", "phase": "start",
                        "model": get_vlm_model(),
                        "searches_allowed": self.max_search_calls},
        )

        finish_reason = None

        for step in range(1, self.max_steps + 1):
            self.steps = step

            exhausted = self._out_of_budget()
            if exhausted:
                finish_reason = exhausted
                break

            try:
                response = await vlm_chat(
                    client,
                    model=get_vlm_model(),
                    messages=messages,
                    tools=TOOLS,
                    tool_choice="auto",
                    temperature=0,          # reproducibility for the A/B
                    timeout=LLM_TIMEOUT_S,
                )
            except Exception as e:
                # Includes providers that reject `tools=`. If we already have
                # results, keep them; otherwise signal a full fallback.
                log.warning(f"Agent step {step} LLM call failed: {e}")
                self._log_decision("agent_llm_error", step=step, error=str(e),
                                   falls_back=self.w.best_overall is None)
                if self.w.best_overall is None:
                    return None
                finish_reason = f"llm error: {e}"
                break

            choice = response.choices[0]
            msg = choice.message
            tool_calls = getattr(msg, "tool_calls", None) or []

            if not tool_calls:
                # The model answered in prose instead of acting. Nudge once, then
                # stop — a model that won't use its tools shouldn't spin.
                text = (msg.content or "").strip()[:200]
                log.info(f"Agent step {step}: no tool call ({text!r}).")
                self._log_decision("agent_no_tool_call", step=step, text=text)
                messages.append({"role": "assistant", "content": msg.content or ""})
                messages.append({"role": "user", "content":
                                 "Call one of the available tools. Do not reply in prose."})
                if step >= 2:
                    finish_reason = "model stopped calling tools"
                    break
                continue

            # Record the assistant turn verbatim so the model sees its own history.
            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name,
                                  "arguments": tc.function.arguments}}
                    for tc in tool_calls
                ],
            })

            stop = False
            for tc in tool_calls:
                # A single step can request several tools; re-check between them
                # so a disconnect mid-step stops the remaining scraper work too.
                if self.w.cancelled():
                    finish_reason = "client disconnected"
                    stop = True
                    break
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}

                if name == "finish":
                    finish_reason = args.get("reason") or "model chose to stop"
                    self.trace.append({"step": step, "action": "finish",
                                       "reason": finish_reason})
                    self.w.log(
                        f"Agent decided to stop: {finish_reason}",
                        agent_step={"step": step, "action": "finish",
                                    "phase": "result", "reason": finish_reason},
                    )
                    result: Dict[str, Any] = {"ok": True}
                    stop = True
                elif name == "search_marketplaces":
                    result = await self._do_search(args)
                elif name == "search_by_image":
                    result = await self._do_image_search(args)
                elif name == "diagnose_top_matches":
                    result = await self._do_diagnose(args)
                else:
                    result = {"error": f"unknown tool '{name}'"}

                # One line per tool call, whatever the tool — including unknown
                # tools and malformed arguments (raw_args is what the model sent).
                self._log_decision("agent_tool_call", step=step, tool=name, args=args,
                                   raw_args=tc.function.arguments, result=result)
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "name": name, "content": json.dumps(result)})

            if stop:
                break

            # Volunteer the stop condition rather than waiting to be asked: the
            # model can see the score, but making the threshold explicit prevents
            # it burning budget on an already-good result.
            if (self.w.best_overall
                    and self.w.best_overall.fars_score >= self.w.confidence_threshold):
                finish_reason = (f"target reached "
                                 f"({int(self.w.best_overall.fars_score * 100)}%)")
                self.w.log(f"Agent stopping: {finish_reason}.")
                break
        else:
            finish_reason = "step budget exhausted"

        self.w.strategy = "agent"
        self.w.agent_trace = self.trace
        self._log_decision("agent_end", finish_reason=finish_reason, steps=self.steps,
                           search_calls=self.search_calls,
                           best_pct=int(self.w.best_overall.fars_score * 100)
                                    if self.w.best_overall else 0)
        self.w.log(f"Agent finished after {self.steps} step(s), "
                   f"{self.search_calls} search(es): {finish_reason}.")
        log.info(f"Agent trace for {self.w.query_item.category}: "
                 f"{json.dumps(self.trace)}")

        if not self.w.best_overall:
            # The agent ran but found nothing — let the caller try the ladder.
            log.info("Agent produced no candidates; falling back to the ladder.")
            return None
        return self.w.best_overall
