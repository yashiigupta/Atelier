"""
Shopping assistant: a small tool-calling agent for the refine-chat, with three
tools (filter_results, refine_search, explain_match).

STATELESS: the browser sends its memory and current results each message; we
run at most MAX_STEPS model turns and return updated memory plus one action.
STRICTLY ADDITIVE, like agent.py: if the LLM can't be used or anything fails,
rule_based() (a port of the old browser parser) answers instead.
"""

import json
import re
from typing import Annotated, Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.core.config import get_openai_client, get_vlm_model
from app.core.decision_trace import DecisionTrace
from app.core.logging_config import get_logger
from app.core.vlm_breaker import vlm_chat, vlm_ready
from app.planner.worker import MARKETPLACE_NAMES
from app.schemas.fashion import FARSSubScores
from app.tools.ranking import fars

log = get_logger(__name__)

MAX_STEPS = 3          # model turns per message (each is one LLM call)
LLM_TIMEOUT_S = 15
MAX_REPLY = 400

# --- Request models: the Field limits are the JSON contract with the frontend.


class AssistantMemory(BaseModel):
    max_price: Optional[float] = Field(None, ge=0, le=10_000_000)
    min_price: Optional[float] = Field(None, ge=0, le=10_000_000)
    marketplaces: List[Annotated[str, Field(max_length=40)]] = Field(default_factory=list, max_length=10)
    notes: str = Field("", max_length=200)
    count: Optional[int] = Field(None, ge=1, le=5)


class AssistantItem(BaseModel):
    id: int
    category: str = Field(max_length=80)
    color: str = Field(max_length=80)
    fabric: Optional[str] = Field(None, max_length=80)
    pattern: Optional[str] = Field(None, max_length=80)
    keywords: Optional[str] = Field(None, max_length=300)


class ResultCard(BaseModel):
    title: str = Field(max_length=300)
    brand: str = Field("", max_length=120)
    price: float
    marketplace: str = Field(max_length=40)
    fars_score: float = Field(ge=0, le=1)
    sub_scores: Optional[FARSSubScores] = None  # missing -> explain_match gives the total only
    explanation: str = Field("", max_length=1000)
    label: Optional[str] = Field(None, max_length=40)


class AssistantRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    memory: AssistantMemory = Field(default_factory=AssistantMemory)
    budget_hint: str = Field("", max_length=500)  # the search hint, first message only
    items: List[AssistantItem] = Field(default_factory=list, max_length=6)
    # JSON keys are strings; pydantic converts "3" -> 3. Unknown ids are ignored in _State.
    results: Dict[int, Annotated[List[ResultCard], Field(max_length=5)]] = Field(default_factory=dict)


def _rupees(v: float) -> str:
    return f"₹{int(v)}" if float(v).is_integer() else f"₹{v}"


def budget_text(mem: AssistantMemory) -> str:
    """Memory's budget as a phrase fars.parse_price_constraint reads back."""
    lo, hi = mem.min_price, mem.max_price
    if lo and hi:
        return f"between {_rupees(lo)} and {_rupees(hi)}"
    if hi:
        return f"under {_rupees(hi)}"
    if lo:
        return f"over {_rupees(lo)}"
    return ""


class _State:
    """One turn's working copy. Tools mutate this, never the request."""

    def __init__(self, req: AssistantRequest):
        self.memory = req.memory.model_copy(deep=True)
        self.items = {it.id: it.model_copy(deep=True) for it in req.items}
        self.results = {k: v for k, v in req.results.items() if k in self.items}
        self.action: Dict[str, Any] = {"type": "none"}
        # A budget typed with the original search seeds memory the first time.
        pc = fars.parse_price_constraint(req.budget_hint) or {}
        if self.memory.min_price is None and self.memory.max_price is None:
            self.memory.min_price, self.memory.max_price = pc.get("min"), pc.get("max")

    def set_action(self, action: Dict[str, Any]) -> None:
        """A rerun is never replaced by a filter; otherwise the latest action wins."""
        if not (self.action["type"] == "rerun" and action["type"] == "filter"):
            self.action = action

    def response(self, reply: str, source: str) -> Dict[str, Any]:
        # Read budget/count from memory at the end, so a later filter still reaches the rerun.
        if self.action["type"] == "rerun":
            self.action.update(budget_text=budget_text(self.memory), count=self.memory.count)
        return {"reply": (reply or "").strip()[:MAX_REPLY], "memory": self.memory.model_dump(),
                "source": source, "action": self.action}


# --- Tools: (state, args) -> dict. Bad input returns {"error"} and changes nothing.

def _item_ids(state: _State, args: dict):
    """(ids, None) for the requested items (default: all), or (None, error)."""
    try:
        ids = [int(i) for i in (args.get("item_ids") or state.items)]
    except (TypeError, ValueError):
        return None, "item_ids must be integers"
    unknown = [i for i in ids if i not in state.items]
    if unknown:
        return None, f"unknown item ids {unknown}; valid ids are {list(state.items)}"
    return ids, None


def _merged_prices(mem: AssistantMemory, args: dict):
    """(min, max, None) with args laid over memory (null or 0 clears), or an error."""
    lo = (args["min_price"] if "min_price" in args else mem.min_price) or None
    hi = (args["max_price"] if "max_price" in args else mem.max_price) or None
    for v in (lo, hi):
        if v is not None and (not isinstance(v, (int, float)) or v < 0):
            return None, None, "prices must be non-negative numbers"
    if lo is not None and hi is not None and lo > hi:
        return None, None, f"min_price {lo} is above max_price {hi}"
    return lo, hi, None


def filter_results(state: _State, args: dict) -> dict:
    lo, hi, err = _merged_prices(state.memory, args)
    if err:
        return {"error": err}
    markets = state.memory.marketplaces
    if "marketplaces" in args:
        canonical = {m.lower(): m for m in MARKETPLACE_NAMES}
        asked = [str(m).strip().lower() for m in (args["marketplaces"] or [])]
        bad = [m for m in asked if m not in canonical]
        if bad:
            return {"error": f"unknown marketplaces {bad}; choose from {list(MARKETPLACE_NAMES)}"}
        markets = [canonical[m] for m in asked]

    state.memory.min_price, state.memory.max_price, state.memory.marketplaces = lo, hi, markets
    pc = {"min": lo, "max": hi, "exclusive_max": False}
    wanted = {m.lower() for m in markets}
    keep = {str(item_id): [rank for rank, c in enumerate(cards, 1)
                           if fars.price_within(c.price, pc)   # unknown prices (<=0) are kept
                           and (not wanted or c.marketplace.lower() in wanted)]
            for item_id, cards in state.results.items()}
    state.set_action({"type": "filter", "keep": keep})
    return {"kept": keep, "shown": sum(len(r) for r in keep.values())}


_TEXT_FIELDS = ("color", "category", "fabric", "pattern", "keywords")


def refine_search(state: _State, args: dict) -> dict:
    ids, err = _item_ids(state, args)
    if err:
        return {"error": err}
    changes = args.get("changes") or {}
    if not isinstance(changes, dict):
        return {"error": "changes must be an object"}
    text = {k: str(changes[k]).strip()[:60] for k in _TEXT_FIELDS
            if changes.get(k) and str(changes[k]).strip()}
    lo, hi, err = _merged_prices(state.memory, changes)
    if err:
        return {"error": err}
    count = changes.get("count")
    if count is not None and (not isinstance(count, int) or not 1 <= count <= 5):
        return {"error": "count must be 1, 2, 3, 4 or 5"}
    if not text and count is None and "min_price" not in changes and "max_price" not in changes:
        return {"error": "changes was empty; say what to change (colour, category, budget...)"}

    result = {"rerun_items": ids, "changes": text}
    if state.memory.marketplaces:  # a new search covers every marketplace
        result["note"] = "marketplace filter cleared for the new search"
    state.memory.min_price, state.memory.max_price, state.memory.marketplaces = lo, hi, []
    if count is not None:
        state.memory.count = count
    if "keywords" in text:  # style words ("formal") are searched verbatim by the worker
        state.memory.notes = text["keywords"]
    for i in ids:
        state.items[i] = state.items[i].model_copy(update=text)
    state.set_action({"type": "rerun", "item_ids": ids,
                      "items": [{"id": i, **text} for i in ids]})
    return {**result, "budget": budget_text(state.memory) or "none", "count": state.memory.count}


# (attr, weight, sub-score field, assessable flag or None = always), as in fars.py.
_COMPONENTS = [
    ("visual", fars.W_VISUAL, "visual", None),
    ("colour", fars.W_COLOR, "color", "color_assessable"),
    ("fabric", fars.W_FABRIC, "fabric", "fabric_assessable"),
    ("pattern", fars.W_PATTERN, "pattern", "pattern_assessable"),
    ("fit", fars.W_FIT, "fit", "fit_assessable"),
    ("price", fars.W_PRICE, "price", "price_assessable"),
    ("availability", fars.W_AVAILABILITY, "availability", None),
]

ORDER_NOTE = ("Slot #1 favours a colour match with a usable listing, and the other "
              "slots are variety picks (Budget pick, Design match).")


def explain_match(state: _State, args: dict) -> dict:
    try:
        item_id, rank = int(args.get("item_id")), int(args.get("rank"))
    except (TypeError, ValueError):
        return {"error": "item_id and rank must be integers"}
    cards = state.results.get(item_id)
    if not cards:
        return {"error": f"no results for item {item_id}; items with results: {list(state.results)}"}
    if not 1 <= rank <= len(cards):
        return {"error": f"rank must be 1-{len(cards)} for item {item_id}"}

    card = cards[rank - 1]
    pct = round(card.fars_score * 100)
    out = {"title": card.title, "marketplace": card.marketplace, "price": card.price,
           "label": card.label, "total_pct": pct, "explanation": card.explanation}
    if card.fars_score > cards[0].fars_score:  # the "why is #2 below #1" case
        out["order_note"] = ORDER_NOTE
    summary = f"#{rank} ({card.title[:50]}, {card.marketplace}) scores {pct}%"
    sub = card.sub_scores
    if sub is None:
        out["summary"] = summary + "."
        return out

    # weight x score renormalised over assessable parts, as FARS does -> sums to total_pct.
    rows = [(attr, w, getattr(sub, field)) for attr, w, field, flag in _COMPONENTS
            if flag is None or getattr(sub, flag)]
    weight_sum = sum(w for _, w, _ in rows)  # never 0: visual is always assessable
    out["contributions"] = [{"attr": a, "score": round(s, 2),
                             "points": round(100 * w * s / weight_sum, 1)} for a, w, s in rows]
    out["not_assessable"] = [a for a, _, _, flag in _COMPONENTS if flag and not getattr(sub, flag)]
    top = sorted(out["contributions"], key=lambda c: -c["points"])[:3]
    summary += ", mostly from " + ", ".join(f"{c['attr']} ({c['points']:g} pts)" for c in top)
    if out["not_assessable"]:
        summary += f"; {', '.join(out['not_assessable'])} couldn't be judged from the listing"
    out["summary"] = summary + "."
    return out


TOOL_FUNCS = {"filter_results": filter_results, "refine_search": refine_search,
              "explain_match": explain_match}

# Plain "number", not ["number", "null"]: some OpenAI-compatible providers
# reject union types in tool schemas, so 0 (or null) removes a limit.
_PRICE = {"type": "number", "description": "Rupees. 0 removes this limit."}

TOOLS = [
    {"type": "function", "function": {
        "name": "filter_results",
        "description": "Narrow the shown results by budget and/or marketplace. No new search.",
        "parameters": {"type": "object", "properties": {
            "max_price": _PRICE, "min_price": _PRICE,
            "marketplaces": {"type": "array",
                             "items": {"type": "string", "enum": list(MARKETPLACE_NAMES)},
                             "description": "Only show these. Empty list shows all."}}}}},
    {"type": "function", "function": {
        "name": "refine_search",
        "description": "Search again with changed attributes, budget or option count.",
        "parameters": {"type": "object", "properties": {
            "item_ids": {"type": "array", "items": {"type": "integer"},
                         "description": "Items to re-search. Omit for all."},
            "changes": {"type": "object", "properties": {
                "color": {"type": "string"}, "category": {"type": "string"},
                "fabric": {"type": "string"}, "pattern": {"type": "string"},
                "keywords": {"type": "string", "description": "Style words, e.g. 'formal'."},
                "max_price": _PRICE, "min_price": _PRICE,
                "count": {"type": "integer", "description": "Options per item, 1-5."}}}},
            "required": ["changes"]}}},
    {"type": "function", "function": {
        "name": "explain_match",
        "description": "Explain one result's score from its sub-scores.",
        "parameters": {"type": "object", "properties": {
            "item_id": {"type": "integer"},
            "rank": {"type": "integer", "description": "1-based position in that item's results."}},
            "required": ["item_id", "rank"]}}},
]

SYSTEM_PROMPT = """You are the shopping assistant of a fashion search app. \
The shopper is looking at search results and chatting to adjust them.
- Use ONLY the data given. Never invent products, prices or attributes.
- filter_results narrows what is shown. refine_search searches again: use it when \
the shopper wants something different, or when a filter would leave nothing. \
explain_match answers "why" questions.
- MEMORY holds earlier constraints. Keep them unless the shopper changes them.
- If the request is ambiguous, ask ONE short clarifying question instead of calling a tool.
- Reply in at most 2 sentences of plain text.
Input JSON: items rows are [id, category, colour]; results rows are \
[item_id, rank, title, price, marketplace, match_pct, label]."""


# --- Deterministic fallback: port of applyRefinements() in frontend/app.js.

REFINE_COLORS = ['black', 'white', 'red', 'blue', 'green', 'pink', 'purple', 'lavender',
                 'maroon', 'beige', 'cream', 'brown', 'grey', 'gray', 'navy', 'orange', 'yellow', 'teal',
                 'olive', 'mustard', 'indigo', 'rust', 'peach', 'magenta', 'violet', 'gold', 'silver', 'ivory']
HELP_REPLY = ("I can narrow these results ('under ₹1000', 'only Myntra'), search again "
              "('in blue', '3 options'), or explain a match ('why is #2 here?').")


def rule_based(req: AssistantRequest) -> Dict[str, Any]:
    state = _State(req)
    low = req.message.lower()
    words = re.split(r"[^a-z]+", low)
    pc = fars.parse_price_constraint(low) or {}
    prices = {k: pc[src] for k, src in (("max_price", "max"), ("min_price", "min"))
              if pc.get(src) is not None}

    if "why" in words and state.results:
        m = re.search(r"#\s*(\d)", low)
        r = explain_match(state, {"item_id": next(iter(state.results)),
                                  "rank": int(m.group(1)) if m else 1})
        return state.response(r.get("error") or f"{r['summary']} {r.get('order_note', '')}", "rules")

    markets = [m for m in MARKETPLACE_NAMES if m.lower() in words]
    if markets:
        r = filter_results(state, {"marketplaces": markets, **prices})
        reply = r.get("error") or f"Showing {r['shown']} results from {', '.join(markets)}."
        return state.response(reply, "rules")

    changes = dict(prices)
    colour = next((c for c in REFINE_COLORS if c in words), None)
    if colour:
        changes["color"] = colour
    n = re.search(r"\b([135])\s*options?\b", low)
    if n:
        changes["count"] = int(n.group(1))
    if not changes:
        return state.response(HELP_REPLY, "rules")

    r = refine_search(state, {"changes": changes})   # all pieces, like the old parser
    if "error" in r:
        return state.response(f"Sorry, I couldn't apply that: {r['error']}.", "rules")
    said = [f"{k} {v}" for k, v in r["changes"].items()]
    said += [r["budget"]] if r["budget"] != "none" else []
    said += [f"{r['count']} option(s) per piece"] if "count" in changes else []
    return state.response(f"Searching again with {', '.join(said)}.", "rules")


# --- The loop.

FALLBACK_REPLY = "Done. Tell me if you'd like anything else changed."


async def _llm_turn(client, req: AssistantRequest, trace: DecisionTrace) -> Dict[str, Any]:
    state = _State(req)
    user = {"memory": state.memory.model_dump(),
            "items": [[it.id, it.category, it.color] for it in state.items.values()],
            "results": [[i, rank, c.title[:80], c.price, c.marketplace,
                         round(c.fars_score * 100), c.label]
                        for i, cards in state.results.items() for rank, c in enumerate(cards, 1)],
            "message": req.message}
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(user, separators=(",", ":"), ensure_ascii=False)},
    ]
    for step in range(1, MAX_STEPS + 1):
        response = await vlm_chat(client, model=get_vlm_model(), messages=messages,
                                  tools=TOOLS, tool_choice="auto", temperature=0,
                                  timeout=LLM_TIMEOUT_S)
        msg = response.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None) or []
        if not tool_calls:  # plain text is the final reply (or a clarifying question)
            return state.response((msg.content or "").strip() or FALLBACK_REPLY, "llm")

        messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in tool_calls]})
        for tc in tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = None
            if name not in TOOL_FUNCS:
                result = {"error": f"unknown tool '{name}'"}
            elif not isinstance(args, dict):
                result = {"error": "arguments must be a JSON object"}
            else:
                result = TOOL_FUNCS[name](state, args)
            trace.write("assistant_tool_call", step=step, tool=name, args=args, result=result)
            messages.append({"role": "tool", "tool_call_id": tc.id, "name": name,
                             "content": json.dumps(result)})
    return state.response(FALLBACK_REPLY, "llm")  # step budget spent mid tool calls


async def run_assistant(req: AssistantRequest) -> Dict[str, Any]:
    trace = DecisionTrace("assistant")
    client = get_openai_client()
    if client is None or not vlm_ready():
        trace.write("assistant_fallback",
                    reason="no VLM configured" if client is None else "VLM rate-limited")
        return rule_based(req)
    try:
        return await _llm_turn(client, req, trace)
    except Exception as e:
        log.warning(f"Assistant LLM turn failed, using rules: {e}")
        trace.write("assistant_fallback", reason=str(e))
        return rule_based(req)
