// Atelier — recorded demo.
// Loaded before app.js on the static (Vercel) build. It answers the app's /api/*
// calls from recordings made against the real server (demo/record_demo.py), so
// the unchanged frontend runs with no backend. Searches replay with their real
// events; long waits are shortened so a search takes seconds, not minutes.
(() => {
    const BASE = '/static/demo/';
    const MAX_GAP_MS = 1200;          // cap on the wait between two replayed events
    const REPO_URL = 'https://github.com/yashiigupta/Atelier';
    const realFetch = window.fetch.bind(window);

    let site = {};                    // recorded /api/meta, capabilities, benchmark
    let samples = [];                 // [{file, image, label}] from recordings/index.json
    let current = null;               // recording of the sample photo in use
    let pendingSearch = null;         // follow-up search queued by a chip that reruns

    const sleep = ms => new Promise(r => setTimeout(r, ms));
    const json = (obj, status = 200) => new Response(JSON.stringify(obj),
        { status, headers: { 'Content-Type': 'application/json' } });

    async function getJson(path) {
        try {
            const r = await realFetch(BASE + path);
            return r.ok ? await r.json() : null;
        } catch (e) { return null; }
    }

    const ready = (async () => {
        const [s, idx] = await Promise.all([getJson('recordings/site.json'), getJson('recordings/index.json')]);
        site = s || {};
        samples = idx || [];
    })();

    // Stream recorded events in the same "data: {...}" format the server sends.
    function replay(events) {
        const enc = new TextEncoder();
        let cancelled = false;
        const body = new ReadableStream({
            async start(ctrl) {
                let last = 0;
                for (const [t, evt] of events) {
                    await sleep(Math.min(Math.max(t - last, 0), MAX_GAP_MS));
                    last = t;
                    if (cancelled) return;
                    ctrl.enqueue(enc.encode(`data: ${JSON.stringify(evt)}\n\n`));
                }
                ctrl.close();
            },
            cancel() { cancelled = true; },
        });
        return new Response(body, { headers: { 'Content-Type': 'text/event-stream' } });
    }

    async function analyze(form) {
        const file = form && form.get('image');
        const sample = file && samples.find(s => s.image === file.name);
        current = sample ? await getJson('recordings/' + sample.file) : null;
        pendingSearch = null;
        if (!current) return json({ detail: 'Only the sample photos work in this demo.' }, 503);
        await sleep(1500);            // detection takes a moment on the real server too
        return json(current.analyze);
    }

    function searchStream() {
        const events = pendingSearch || (current && current.search);
        pendingSearch = null;
        if (!events) return json({ detail: 'This demo can only replay searches for the sample photos.' }, 503);
        return replay(events);
    }

    async function assistant(body) {
        await sleep(800);
        const chip = current && current.chips && current.chips[body.message];
        if (!chip) {
            return json({
                reply: 'This recorded demo can only answer the suggestion chips, which were recorded '
                    + 'on the real server. The live app answers anything you type.',
                action: { type: 'none' }, memory: body.memory,
            });
        }
        const action = chip.response.action || {};
        if (action.type === 'rerun' && !chip.search) {
            return json({ ...chip.response, action: { type: 'none' } });   // no follow-up was recorded
        }
        pendingSearch = action.type === 'rerun' ? chip.search : null;
        if (action.type === 'filter' && chip.keep_urls) {
            // The recorded ranks fit the first search; after a rerun other products
            // are on screen. Rebuild the ranks from the products' links instead.
            const keep = {};
            for (const [id, urls] of Object.entries(chip.keep_urls)) {
                const r = lastResults[id];             // app.js: results on screen
                if (r) keep[id] = r.matches.map((m, i) => urls.includes(m.product.url) ? i + 1 : 0).filter(Boolean);
            }
            return json({ ...chip.response, action: { ...action, keep } });
        }
        return json(chip.response);
    }

    window.fetch = async (input, init = {}) => {
        const url = typeof input === 'string' ? input : input.url;
        const path = new URL(url, location.href).pathname;
        if (!path.startsWith('/api/')) return realFetch(input, init);
        await ready;
        switch (path) {
            case '/api/meta': return json(site.meta || {});
            case '/api/vision/capabilities': return json(site.capabilities || {});
            case '/api/benchmark/results': return site.benchmark ? json(site.benchmark) : json({}, 404);
            case '/api/vision/analyze': return analyze(init.body);
            case '/api/search/stream': return searchStream();
            case '/api/assistant': return assistant(JSON.parse(init.body));
            case '/api/vision/decompose_text':
                notice('Describing an outfit in words needs the live server. Pick a sample photo instead.');
                return json({ items: [] });
            default: return json({ detail: 'Not available in the recorded demo.' }, 404);
        }
    };

    // ---- banner with the sample photos ----
    const banner = document.createElement('div');
    banner.className = 'demo-banner';
    banner.innerHTML = `
        <p><b>Recorded demo.</b> Pick a sample photo: it replays a real search recorded on the
        live server, step by step. <a href="${REPO_URL}" target="_blank" rel="noopener">Code on GitHub</a></p>
        <div class="demo-samples"></div>
        <p class="demo-notice" role="status"></p>`;
    document.body.prepend(banner);

    let noticeTimer = null;
    function notice(text) {
        const el = banner.querySelector('.demo-notice');
        el.textContent = text;
        clearTimeout(noticeTimer);
        noticeTimer = setTimeout(() => { el.textContent = ''; }, 6000);
    }

    ready.then(() => {
        const box = banner.querySelector('.demo-samples');
        if (!samples.length) { box.textContent = 'No recordings yet: run demo/record_demo.py.'; return; }
        for (const s of samples) {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.title = s.label;
            btn.innerHTML = `<img src="${BASE}samples/${encodeURIComponent(s.image)}" alt="">`;
            btn.querySelector('img').alt = 'Sample: ' + s.label;
            btn.addEventListener('click', () => pickSample(s));
            box.appendChild(btn);
        }
    });

    async function pickSample(s) {
        // flowState and handleImage come from app.js (same page, classic scripts).
        if (flowState === 'searching') { notice('Wait for the current search to finish.'); return; }
        const rec = await getJson('recordings/' + s.file);
        const img = await realFetch(BASE + 'samples/' + encodeURIComponent(s.image)).catch(() => null);
        if (!rec || !img || !img.ok) { notice('Could not load that sample.'); return; }
        const blob = await img.blob();
        // Use the strategy the search was recorded with (prefs is app.js's).
        prefs.strategy = rec.strategy;
        const toggle = document.getElementById('strategy-agent');
        if (toggle) toggle.checked = rec.strategy === 'agent';
        // Open the chat if it isn't yet, and let the greeting finish first.
        const opening = document.getElementById('chat-shell').style.display === 'none';
        document.getElementById('btn-start-chat').click();
        if (opening) await sleep(900);
        handleImage(new File([blob], s.image, { type: blob.type || 'image/jpeg' }));
    }

    // Own photos can't be searched without the server: point to the samples instead.
    const useSamples = () => notice('Searching your own photo needs the live server. Pick a sample photo above.');
    document.addEventListener('click', e => {
        if (!e.target.closest('#chat-attach')) return;
        e.preventDefault();
        e.stopPropagation();
        useSamples();
    }, true);
    document.addEventListener('drop', e => {
        if (!e.target.closest('#chat-log')) return;
        e.preventDefault();
        e.stopPropagation();
        document.getElementById('chat-log').classList.remove('drag');
        useSamples();
    }, true);
    document.addEventListener('DOMContentLoaded', () => {
        const toggle = document.getElementById('strategy-agent');
        if (toggle) {
            toggle.disabled = true;
            toggle.parentElement.title = 'Each sample replays the mode it was recorded with.';
        }
    });
})();
