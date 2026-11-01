from fastapi import APIRouter, Request

from app.core.security import check_search_rate
from app.planner.assistant import AssistantRequest, run_assistant

router = APIRouter(tags=["Assistant"])


@router.post("/assistant")
async def chat(request: Request, body: AssistantRequest):
    """One refine-chat turn. Stateless: the browser sends its memory and the
    results it is showing, and gets back a reply, updated memory and an action.
    An invalid body is a 422 from the AssistantRequest model."""
    # Up to MAX_STEPS LLM calls per message, so it gets its own budget.
    check_search_rate(request, "assistant")
    # No try/except: run_assistant already falls back to rules on LLM failure.
    return await run_assistant(body)
