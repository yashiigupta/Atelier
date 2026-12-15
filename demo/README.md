# Recorded demo

A free, always-on version of Atelier for sharing a link. It is the real frontend,
but instead of calling the server it replays searches that were recorded on the
real server: garment detection, every streamed search step (including the agent's
decisions), the results, and the assistant's answers to the suggestion chips.
Uploading your own photo or typing your own question needs the live app.

## Record (server running locally)

    venv/bin/python demo/record_demo.py demo/samples/*.jpg

Use your own photos or free-licence ones (Pexels, Unsplash). Each photo takes a
few minutes; `--pause` spaces out LLM calls for free-tier rate limits.

## Preview and deploy

    bash demo/build.sh && python3 -m http.server -d demo/dist 8080

Vercel: import the GitHub repo, keep the default settings (vercel.json sets the
build), deploy.
