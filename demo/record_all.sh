#!/usr/bin/env bash
# One command for the recorded demo: start the server (unless one is already
# running), record the photos, build demo/dist, stop the server.
#   bash demo/record_all.sh                                  # every photo in demo/samples
#   bash demo/record_all.sh demo/samples/look3-menswear.jpg  # just these
set -euo pipefail
cd "$(dirname "$0")/.."

if curl -s -o /dev/null http://127.0.0.1:8000/api/meta; then
    echo "Using the server already running on port 8000."
else
    echo "Starting the server (log: demo/server.log)..."
    unset FSA_REPLAY          # search the marketplaces live, not from a replay folder
    (cd backend && exec ../venv/bin/uvicorn app.main:app --port 8000) > demo/server.log 2>&1 &
    SERVER_PID=$!
    trap 'kill "$SERVER_PID" 2>/dev/null' EXIT
    for _ in $(seq 90); do
        curl -s -o /dev/null http://127.0.0.1:8000/api/meta && break
        kill -0 "$SERVER_PID" 2>/dev/null || { echo "The server stopped; see demo/server.log"; exit 1; }
        sleep 2
    done
fi

[ $# -gt 0 ] || set -- demo/samples/*.jpg
venv/bin/python demo/record_demo.py "$@"
bash demo/build.sh
echo "Done. Preview: python3 -m http.server -d demo/dist 8080  ->  http://localhost:8080"
