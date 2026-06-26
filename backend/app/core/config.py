import os
from dotenv import load_dotenv
from openai import AsyncOpenAI

# Load env variables from backend/.env
dotenv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), ".env")
load_dotenv(dotenv_path)

# ---------------------------------------------------------------------------
# Vision-Language Model provider (swappable).
#
# The decomposition + verification steps talk to an OpenAI-COMPATIBLE endpoint,
# so switching providers is a pure env change — no code edits:
#
#   Gemini (default):
#     VLM_API_KEY=...              (or legacy GEMINI_API_KEY)
#     VLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
#     VLM_MODEL=gemini-2.5-flash
#
#   OpenRouter (free vision models, larger free allowance):
#     VLM_API_KEY=sk-or-...
#     VLM_BASE_URL=https://openrouter.ai/api/v1
#     VLM_MODEL=qwen/qwen-2-vl-7b-instruct   (or meta-llama/llama-3.2-11b-vision-instruct)
#
#   OpenAI:
#     VLM_API_KEY=sk-...
#     VLM_BASE_URL=https://api.openai.com/v1
#     VLM_MODEL=gpt-4o-mini
#
# If no key is configured, the pipeline falls back to LOCAL FASHN-only
# decomposition (no API calls, no quota) — see vision_tool.py.
# ---------------------------------------------------------------------------

VLM_API_KEY = os.environ.get("VLM_API_KEY") or os.environ.get("GEMINI_API_KEY")
VLM_BASE_URL = os.environ.get(
    "VLM_BASE_URL",
    "https://generativelanguage.googleapis.com/v1beta/openai/"
)
VLM_MODEL = os.environ.get("VLM_MODEL", "gemini-2.5-flash")

client = None
if VLM_API_KEY:
    client = AsyncOpenAI(api_key=VLM_API_KEY, base_url=VLM_BASE_URL)


def get_openai_client() -> AsyncOpenAI:
    return client


def get_vlm_model() -> str:
    return VLM_MODEL
