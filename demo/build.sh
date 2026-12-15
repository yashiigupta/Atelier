#!/usr/bin/env bash
# Builds the static recorded demo into demo/dist: the real frontend plus demo.js,
# the recordings and the sample photos. Vercel runs this (see vercel.json).
# To preview locally:  bash demo/build.sh && python3 -m http.server -d demo/dist 8080
set -euo pipefail
cd "$(dirname "$0")/.."

rm -rf demo/dist
mkdir -p demo/dist/static/demo
cp -R frontend/. demo/dist/static/
cp demo/demo.js demo/demo.css demo/dist/static/demo/
cp -R demo/recordings demo/samples demo/dist/static/demo/

# Same page as the real app, with the demo script loaded before app.js.
sed 's#<script src="/static/app.js"></script>#<link rel="stylesheet" href="/static/demo/demo.css"><script src="/static/demo/demo.js"></script><script src="/static/app.js"></script>#' \
    frontend/index.html > demo/dist/index.html
grep -q 'demo/demo.js' demo/dist/index.html || { echo "build: could not add demo.js to index.html" >&2; exit 1; }
echo "Built demo/dist"
