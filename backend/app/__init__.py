"""Fashion Search Agent.

Single source of truth for the app version. The UI badge read "v1.0" while
FastAPI declared "0.1.0" — two hand-maintained numbers that had already drifted.
The frontend now reads this value from /api/meta rather than hardcoding it.
"""

__version__ = "0.2.0"
