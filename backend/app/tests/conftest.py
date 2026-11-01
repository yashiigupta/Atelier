"""
Pytest setup shared by every test module.

Any test that runs a worker's execute() or the agent loop writes a decision
trace (app/core/decision_trace.py). Point those at a throwaway directory so the
test suite never adds files to the developer's real data/traces.

Tests that check trace or replay files set FSA_TRACE_DIR / FSA_REPLAY_DIR
themselves, so they are also safe when run without pytest.
"""

import os
import tempfile

os.environ.setdefault("FSA_TRACE_DIR", tempfile.mkdtemp(prefix="fsa-test-traces-"))
