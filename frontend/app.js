// ============================================================
// Atelier — chat-first fashion search assistant
// ============================================================

// ---- global state ----
let uploadedFile = null;
let originalImage = null;
let decomposedItems = [];          // user-drawn regions to search
let uploadCanvas = null;           // the in-chat canvas (per image card)
let drawMode = false, isDrawing = false, drawStartPx = null;
const prefs = { budgetText: "", colorNote: "", count: 3, strategy: "ladder" };
const hintParts = [];              // free-text the user typed
let flowState = "await_input";     // await_input | drawing | prefs | searching | done
let searchEnded = false;           // set once the current search has shown its ending
let searchSeq = 0;                 // bumped per search and on reset; older streams go quiet
let lastResults = {};              // item_id -> {category, matches, query_crop, strategy, trace}
let assistantMemory = freshMemory(); // what the shopping assistant remembers between messages
let assistantBusy = false;         // one assistant request at a time
let memorySeeded = false;          // has the assistant seen this search's hint yet?

function freshMemory() {
    return { max_price: null, min_price: null, marketplaces: [], notes: "", count: null };
}

const ITEM_COLORS = ['#ff5a2e', '#ff9a3d', '#ff5470', '#46d19a', '#8ab4ff', '#ffc861'];
const LABEL_COLORS = { "Best match": "#ff5a2e", "Budget pick": "#46d19a", "Design match": "#8ab4ff", "Alternative": "#ff9a3d" };


// ---- chat primitives ----
const chatLog = document.getElementById('chat-log');
const chatForm = document.getElementById('chat-form');
const chatText = document.getElementById('chat-text');
const chatFile = document.getElementById('chat-file');
const chatAttach = document.getElementById('chat-attach');

function scrollDown() { chatLog.scrollTop = chatLog.scrollHeight; }

function bubble(who, html) {
    const row = document.createElement('div');
    row.className = `msg ${who}`;
    row.innerHTML = who === 'agent'
        ? `<span class="avatar">S</span><div class="bubble">${html}</div>`
        : `<div class="bubble">${html}</div>`;
    chatLog.appendChild(row);
    scrollDown();
    return row.querySelector('.bubble');
}

function agentSay(html, delay = 0) {
    if (!delay) return bubble('agent', html);
    return new Promise(res => setTimeout(() => res(bubble('agent', html)), delay));
}
function userSay(html) { return bubble('user', html); }

function card(innerHtml) {
    const row = document.createElement('div');
    row.className = 'msg agent';
    row.innerHTML = `<span class="avatar">S</span><div class="bubble card-bubble">${innerHtml}</div>`;
    chatLog.appendChild(row);
    scrollDown();
    return row.querySelector('.card-bubble');
}

function typingOn() {
    const row = document.createElement('div');
    row.className = 'msg agent';
    row.id = 'typing-row';
    row.innerHTML = `<span class="avatar">S</span><div class="bubble typing"><span></span><span></span><span></span></div>`;
    chatLog.appendChild(row); scrollDown();
}
function typingOff() { const t = document.getElementById('typing-row'); if (t) t.remove(); }

// ============================================================
// Flow
// ============================================================
let _greeted = false;
function greet() {
    if (_greeted) return;
    _greeted = true;
    // Name the marketplaces the backend actually searches, not a hardcoded list.
    const names = MARKETPLACES.length
        ? escapeHtml(MARKETPLACES.slice(0, -1).join(', ')) + ' &amp; ' + escapeHtml(MARKETPLACES.slice(-1)[0])
        : 'India&rsquo;s major marketplaces';
    agentSay(`Hey! I'm <b>Atelier</b> 👋 I hunt down any outfit across ${names}.`);
    setTimeout(() => agentSay("Drop a photo of the fit (or a single piece) and I'll find where to buy it. You can also tell me your budget or vibe."), 500);
}

// Hero -> chat
const landingEl = document.getElementById('landing');
const chatShell = document.getElementById('chat-shell');
const btnStartChat = document.getElementById('btn-start-chat');
if (btnStartChat) btnStartChat.addEventListener('click', () => {
    if (landingEl) landingEl.style.display = 'none';
    if (chatShell) chatShell.style.display = 'flex';
    greet();
    setTimeout(() => chatText && chatText.focus(), 100);
});

// Logo -> home (back to landing) without a hard refresh.
const logoEl = document.querySelector('.logo');
if (logoEl) {
    logoEl.style.cursor = 'pointer';
    logoEl.title = 'Home';
    logoEl.addEventListener('click', goHome);
}
function goHome() {
    // back to the landing without a hard refresh
    if (chatShell) chatShell.style.display = 'none';
    if (landingEl) landingEl.style.display = 'block';
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

// Version badge and marketplace counts come from the backend, not from markup.
// These were four hand-maintained facts (a "v1.0" badge against a 0.1.0 API, and
// "6 marketplaces" written out in three places) with no shared source, so they
// could — and did — drift from the scraper registry that actually defines them.
let MARKETPLACES = [];
(async () => {
    try {
        const r = await fetch('/api/meta'); if (!r.ok) return;
        const m = await r.json();
        MARKETPLACES = m.marketplaces || [];
        const badge = document.getElementById('app-version');
        if (badge && m.version) badge.textContent = `v${m.version}`;
        if (m.marketplace_count) {
            document.querySelectorAll('[data-mkt-count]')
                .forEach(el => { el.textContent = m.marketplace_count; });
        }
    } catch (e) { /* markup keeps its fallback values */ }
})();

// Footer credits the model ACTUALLY loaded. It hardcoded "Marqo-FashionSigLIP",
// which is selectable via FSA_EMBEDDING_MODEL but is not the default — so the
// footer named a model that wasn't running.
(async () => {
    try {
        const r = await fetch('/api/vision/capabilities'); if (!r.ok) return;
        const c = await r.json();
        const el = document.getElementById('footer-model');
        if (el && c.embedding_model) {
            // "patrickjohncyh/fashion-clip" -> "fashion-clip"
            el.textContent = String(c.embedding_model).split('/').pop();
            el.title = `Embedding model: ${c.embedding_model}\nCalibration: ${c.visual_calibration || 'unknown'}`;
        }
    } catch (e) { /* keep the generic label */ }
})();

// Populate the landing headline stat honestly from the last benchmark run.
(async () => {
    try {
        const r = await fetch('/api/benchmark/results'); if (!r.ok) return;
        const d = await r.json();
        const fsa = d && d.metrics && d.metrics["Fashion Search Agent"];
        const accEl = document.getElementById('stat-acc'), fineEl = document.getElementById('stat-fine');
        if (!fsa) return;
        const stale = d.staleness && d.staleness.state !== 'current';
        // Only a ground-truth-verified number is allowed in this slot. The
        // self-graded proxy used to be substituted here, which is how an
        // internal consistency score ended up on the landing page as "90%
        // match confidence". If there are no labels, the stat stays blank and
        // says why.
        if (fsa.verified && !stale) {
            accEl.textContent = `${Math.round(fsa.verified['hit@1'] * 100)}%`;
            fineEl.textContent = `*verified top-1 hit rate on ${fsa.verified.n_queries} human-labelled queries`
                + ` (MRR ${fsa.verified.mrr}, nDCG@5 ${fsa.verified['ndcg@5']}).`;
        } else if (stale) {
            accEl.textContent = '—';
            fineEl.textContent = `*last benchmark run predates the current ranking code — re-run it (see benchmark/ in the repo).`;
        } else {
            accEl.textContent = '—';
            fineEl.textContent = `*not measured yet: verified accuracy needs human-labelled ground truth (see benchmark/ in the repo).`;
        }
    } catch (e) { /* keep the static placeholder */ }
})();

// composer: attach + drag/drop + submit
chatAttach.addEventListener('click', () => chatFile.click());
chatFile.addEventListener('change', e => { if (e.target.files[0]) handleImage(e.target.files[0]); chatFile.value = ''; });
chatLog.addEventListener('dragover', e => { e.preventDefault(); chatLog.classList.add('drag'); });
chatLog.addEventListener('dragleave', () => chatLog.classList.remove('drag'));
chatLog.addEventListener('drop', e => {
    e.preventDefault(); chatLog.classList.remove('drag');
    if (e.dataTransfer.files[0]) handleImage(e.dataTransfer.files[0]);
});
chatForm.addEventListener('submit', e => {
    e.preventDefault();
    const txt = chatText.value.trim();
    if (!txt) return;
    chatText.value = '';
    userSay(escapeHtml(txt));
    handleUserText(txt);
});

// Ladder/Agent toggle: picks the retrieval policy sent with the next search.
const strategyToggle = document.getElementById('strategy-agent');
strategyToggle.addEventListener('change', () => {
    prefs.strategy = strategyToggle.checked ? 'agent' : 'ladder';
});

function escapeHtml(s) { const d = document.createElement('div'); d.textContent = s; return d.innerHTML; }

// Colour vocabulary for conversational refinement ("same but in blue").
const REFINE_COLORS = ['black','white','red','blue','green','pink','purple','lavender',
    'maroon','beige','cream','brown','grey','gray','navy','orange','yellow','teal',
    'olive','mustard','indigo','rust','peach','magenta','violet','gold','silver','ivory'];

// A budget phrase like "under ₹1000" or "around 2k".
const PRICE_PHRASE = /(under|below|upto|up to|less than|around|about|approx|between|over|at least)\s*(?:₹|rs\.?|inr)?\s*[\d,]+\s*k?/i;

// Parse budget / colour / option-count changes out of a chat message and apply
// them to the pending search. Returns human-readable descriptions of what changed.
function applyRefinements(txt) {
    const changes = [];
    const b = txt.match(PRICE_PHRASE);
    if (b) { prefs.budgetText = b[0]; changes.push(`budget ${b[0]}`); }
    const words = txt.toLowerCase().split(/[^a-z]+/);
    const colour = REFINE_COLORS.find(c => words.includes(c));
    if (colour) {
        decomposedItems.forEach(i => { if (i.checked !== false) i.color = colour; });
        changes.push(`colour → ${colour}`);
    }
    const n = txt.match(/\b([135])\s*options?\b/i);
    if (n) { prefs.count = parseInt(n[1]); changes.push(`${n[1]} option${n[1] === '1' ? '' : 's'} per piece`); }
    return changes;
}

async function handleUserText(txt) {
    // Once results are on screen, free text goes to the shopping assistant,
    // which can filter what's shown or rerun the search for chosen pieces.
    if (flowState === 'done' && Object.keys(lastResults).length) return askAssistant(txt);
    hintParts.push(txt);

    if (uploadedFile || decomposedItems.length) {
        if (flowState === 'searching') {
            agentSay("Hold that thought — still searching. You can refine as soon as results land ⏳");
            return;
        }
        const changes = applyRefinements(txt);
        if (flowState === 'done') {
            // Conversational refinement: rerun the SAME pieces with the new
            // constraints instead of forcing a full new search.
            agentSay(changes.length
                ? `On it — same piece${decomposedItems.length > 1 ? 's' : ''}, now with ${changes.map(escapeHtml).join(', ')} 🔁`
                : "Rerunning the search with that in mind 🔁");
            startSearch();
            return;
        }
        agentSay(changes.length
            ? `Got it — ${changes.map(escapeHtml).join(', ')} ✍️`
            : "Noted — I'll factor that into the search 👍");
        return;
    }
    // No image → try to understand the outfit from the text itself.
    typingOn();
    try {
        const fd = new FormData(); fd.append('text', txt);
        const r = await fetch('/api/vision/decompose_text', { method: 'POST', body: fd });
        const data = await r.json();
        typingOff();
        const items = (data && data.items) || [];
        if (items.length) {
            decomposedItems = items.map((it, i) => ({
                id: i + 1, category: it.category || '', color: it.color || '', fabric: it.fabric || null,
                pattern: it.pattern || null, fit: it.fit || null, sleeve: it.sleeve || null,
                neckline: it.neckline || null, length: it.length || null,
                gender: it.gender || 'Women', confidence: 1.0, bounding_box: null, manual: false
            }));
            showTextComponents();
        } else {
            agentSay("I couldn't spot specific pieces there. Try naming them — e.g. “white t-shirt and blue jeans” — or 📎 attach a photo.");
        }
    } catch (e) {
        typingOff();
        agentSay("Hmm, I couldn't parse that. Try naming the pieces, or attach a photo 📎.");
    }
}

// ---- shopping assistant (after results) ----
// Sends the message plus the pieces and the results on screen to
// POST /api/assistant, then applies the action it returns.
async function askAssistant(txt) {
    if (assistantBusy) { agentSay("One moment — still thinking about your last message."); return; }
    assistantBusy = true;
    const mySeq = searchSeq;                    // a reset or new search makes the reply stale
    const stale = () => mySeq !== searchSeq;

    const items = decomposedItems
        .filter(i => i.checked !== false && (i.category || '').trim())
        .slice(0, 6)                            // the backend accepts at most 6 pieces
        .map(i => ({ id: i.id, category: i.category.slice(0, 80), color: (i.color || '').slice(0, 80),
                     fabric: i.fabric || null, pattern: i.pattern || null, keywords: i.keywords || null }));
    // Results only for the pieces we send, at most 5 each. Titles (scraped) and
    // explanations (LLM-written) have no length cap upstream, so clip them here.
    const results = {};
    for (const it of items) {
        const r = lastResults[it.id];
        if (!r) continue;
        results[it.id] = r.matches.slice(0, 5).map(m => ({
            title: m.product.title.slice(0, 300), brand: m.product.brand, price: m.product.price,
            marketplace: m.product.marketplace, fars_score: m.fars_score, sub_scores: m.sub_scores,
            explanation: (m.explanation || '').slice(0, 1000), label: m.label ?? null,
        }));
    }
    // The first message after a search also sends that search's hint, so the
    // assistant's memory starts with the budget the planner saw. Only once: if
    // the user later clears the budget, it must not come back.
    const budget_hint = memorySeeded ? '' : searchHint().slice(0, 500);
    const body = { message: txt.slice(0, 500), memory: assistantMemory, items, results, budget_hint };

    typingOn();
    try {
        const r = await fetch('/api/assistant', {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
        });
        if (!r.ok) throw new Error(await errorDetail(r));
        const data = await r.json();
        if (stale()) return;
        typingOff();
        assistantMemory = data.memory || assistantMemory;
        memorySeeded = true;
        agentSay(escapeHtml(data.reply || ''));     // always escaped: bubbles use innerHTML
        applyAssistantAction(data.action);
    } catch (e) {
        console.error(e);
        if (stale()) return;
        typingOff();
        // A TypeError from fetch means the request never reached the server.
        agentSay('⚠️ ' + escapeHtml(e instanceof TypeError
            ? "I couldn't reach the assistant — is the server still running?" : e.message));
    } finally {
        assistantBusy = false;
    }
}

function applyAssistantAction(a) {
    if (!a) return;
    if (a.type === 'filter') {
        // keep = {item_id: [1-based ranks]} into the lists we sent. lastResults is
        // not changed, so a later filter still sees every original result.
        let shown = 0;
        for (const [id, r] of Object.entries(lastResults)) {
            const ranks = (a.keep || {})[id] || [];
            const kept = r.matches.filter((m, i) => ranks.includes(i + 1));
            if (!kept.length) continue;             // items missing from keep are hidden
            renderProductGroup(id, r.category, kept, r.query_crop, chatLog,
                               { strategy: r.strategy, trace: r.trace });
            shown++;
        }
        if (!shown) agentSay("None of the current results fit that — ask me to search again and I'll look for more.");
    } else if (a.type === 'rerun') {
        // Copy only the fields the assistant changed onto our pieces.
        for (const changed of a.items || []) {
            const item = decomposedItems.find(i => i.id === changed.id);
            if (!item) continue;
            for (const [k, v] of Object.entries(changed)) if (k !== 'id' && v != null) item[k] = v;
        }
        // The assistant's budget replaces any typed earlier: strip old price
        // phrases from the hint so the search sees only prefs.budgetText.
        const PRICE_ALL = new RegExp(PRICE_PHRASE.source, 'gi');
        const cleaned = hintParts.map(h => h.replace(PRICE_ALL, '').trim()).filter(Boolean);
        hintParts.length = 0; hintParts.push(...cleaned);
        prefs.budgetText = a.budget_text || '';
        if (a.count) prefs.count = a.count;
        runSearch(a.item_ids && a.item_ids.length ? a.item_ids : null);
    }
    // type 'none': the reply is all there is.
}

// Clickable follow-ups: one row per search, added by endSearch. runSearch and
// resetChat disable older rows, so only the newest one is ever active.
const REFINE_CHIPS = ["Under ₹1000", "In blue", "Only Myntra", "Why is #1 first?"];
function refineChips() {
    const c = card(`<div class="refine-chips">${REFINE_CHIPS.map(t =>
        `<button class="btn btn-ghost" type="button">${escapeHtml(t)}</button>`).join('')}</div>`);
    c.querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
        const t = b.textContent;
        userSay(escapeHtml(t));
        handleUserText(t);
    }));
}

function retireInteractiveCards() {
    // Chat keeps every old card in the scrollback, and each draw/prefs card
    // uses fixed element ids (#draw-canvas, #components, #btn-prefs, ...).
    // After a "New search", the OLD card's ids hijacked every
    // getElementById-based helper: the garment editor rendered into the old
    // card way up the scrollback and the new card appeared completely dead.
    // Strip ids and disable buttons on superseded cards before creating a new one.
    document.querySelectorAll('.draw-card [id], .prefs-card [id]').forEach(el => {
        if (el.tagName === 'BUTTON') el.disabled = true;
        el.removeAttribute('id');
    });
    document.querySelectorAll('.draw-card button, .prefs-card button, .refine-chips button').forEach(b => b.disabled = true);
}

function showTextComponents() {
    retireInteractiveCards();
    flowState = 'drawing';
    agentSay(`Nice — I broke that into <b>${decomposedItems.length} piece${decomposedItems.length > 1 ? 's' : ''}</b>. Tweak anything, then hit search 👇`);
    const c = card(`<div class="draw-card">
        <div class="components" id="components"></div>
        <button class="btn btn-primary" id="btn-prefs" type="button" style="margin-top:12px;">🔎 Find my haul</button>
    </div>`);
    renderComponents();
    c.querySelector('#btn-prefs').addEventListener('click', e => { e.preventDefault(); startSearch(); });
}

function handleImage(file) {
    if (!file.type.startsWith('image/')) { agentSay("That doesn't look like an image — try a JPG or PNG."); return; }
    uploadedFile = file;
    decomposedItems = [];
    // Drawing state is global; if a previous upload left drawMode=true, the
    // new card's Draw button would TOGGLE IT OFF on first click and drawing
    // looked broken until a full page refresh.
    drawMode = false; isDrawing = false; drawStartPx = null;
    const reader = new FileReader();
    reader.onload = ev => {
        originalImage = new Image();
        originalImage.onload = () => {
            userSay(`<img class="chat-upload" src="${ev.target.result}" alt="uploaded outfit">`);
            showImageCard();
            autoDetectItems(file);
        };
        originalImage.src = ev.target.result;
    };
    reader.readAsDataURL(file);
}

async function autoDetectItems(file) {
    // Automatic decomposition (VLM if configured, local segmentation
    // otherwise). The backend endpoint existed all along; the UI never called
    // it, forcing users to hand-draw every box.
    typingOn();
    setHint('Scanning the photo for garments…');
    try {
        const fd = new FormData();
        fd.append('image', file);
        if (hintParts.length) fd.append('hint', hintParts.join('. ').slice(0, 1900));
        const r = await fetch('/api/vision/analyze', { method: 'POST', body: fd });
        if (!r.ok) throw new Error(`analyze -> ${r.status}`);
        const data = await r.json();
        typingOff();
        const items = (data && data.items) || [];
        if (!items.length) {
            setHint('Nothing auto-detected — draw a box around each garment to get started.');
            return;
        }
        // Append, don't clobber: the user may have drawn boxes while we scanned.
        let nextId = decomposedItems.reduce((m, it) => Math.max(m, it.id), 0);
        items.forEach(it => {
            decomposedItems.push({
                id: ++nextId, category: it.category || '', color: it.color || '',
                fabric: it.fabric || null, pattern: it.pattern || null, fit: it.fit || null,
                sleeve: it.sleeve || null, neckline: it.neckline || null, length: it.length || null,
                gender: it.gender || 'Women', confidence: it.confidence || 0.5,
                bounding_box: it.bounding_box || null, manual: false,
            });
        });
        drawBoxes(); renderComponents();
        setHint('Adjust the labels, box anything I missed, or set preferences.');
        agentSay(`🔍 I spotted <b>${items.length} piece${items.length > 1 ? 's' : ''}</b> automatically — fix any label, add boxes for anything I missed, then set preferences 👇`);
    } catch (e) {
        typingOff();
        setHint('Auto-detect unavailable right now — draw a box around each garment instead.');
    }
}

function showImageCard() {
    retireInteractiveCards();
    flowState = 'drawing';
    agentSay("Love it — scanning it for garments now 🔍 You can also <b>draw a box</b> around any piece yourself 👇");
    const c = card(`
        <div class="draw-card">
            <div class="draw-canvas-wrap"><canvas id="draw-canvas"></canvas></div>
            <div class="draw-tools">
                <button class="btn btn-ghost" id="btn-draw" type="button">✏️ Draw region</button>
                <span class="small-text" id="draw-hint">Click + drag on the image to box a garment.</span>
            </div>
            <div class="components" id="components"></div>
            <button class="btn btn-primary" id="btn-prefs" type="button" style="display:none; margin-top:12px;">🔎 Find my haul</button>
        </div>`);
    uploadCanvas = c.querySelector('#draw-canvas');
    setTimeout(() => { renderImageToCanvas(); }, 30);
    bindDrawing();
    c.querySelector('#btn-draw').addEventListener('click', e => { e.preventDefault(); drawMode ? exitDraw() : enterDraw(); });
    c.querySelector('#btn-prefs').addEventListener('click', e => { e.preventDefault(); startSearch(); });
    renderComponents();
}

// ---- canvas render ----
function renderImageToCanvas() {
    if (!uploadCanvas || !originalImage) return;
    const wrap = uploadCanvas.parentElement;
    const dW = wrap.clientWidth || 420;
    // Was a hard-coded 340. On a phone in portrait that wastes most of the
    // screen and makes garments too small to box accurately, so scale with the
    // viewport within sensible bounds.
    const dH = Math.round(Math.max(260, Math.min(460, window.innerHeight * 0.42)));
    uploadCanvas.width = dW; uploadCanvas.height = dH;
    const ctx = uploadCanvas.getContext('2d');
    ctx.clearRect(0, 0, dW, dH);
    const r = originalImage.width / originalImage.height, cr = dW / dH;
    let w, h, x, y;
    if (r > cr) { w = dW; h = dW / r; x = 0; y = (dH - h) / 2; }
    else { h = dH; w = dH * r; x = (dW - w) / 2; y = 0; }
    ctx.drawImage(originalImage, x, y, w, h);
    uploadCanvas.renderCoords = { x, y, w, h };
    drawBoxes();
}

function drawBoxes() {
    if (!uploadCanvas || !uploadCanvas.renderCoords) return;
    renderImageBase();
    const ctx = uploadCanvas.getContext('2d');
    const { x, y, w, h } = uploadCanvas.renderCoords;
    decomposedItems.forEach((item, idx) => {
        if (!item.bounding_box) return;
        const [ymin, xmin, ymax, xmax] = item.bounding_box;
        const col = ITEM_COLORS[idx % ITEM_COLORS.length];
        const on = item.checked !== false;
        const bx = x + xmin * w, by = y + ymin * h, bw = (xmax - xmin) * w, bh = (ymax - ymin) * h;
        // Checked = solid bright box; unchecked = faded dashed (visually "off").
        ctx.strokeStyle = on ? col : col + '55';
        ctx.lineWidth = on ? 3 : 1.5;
        if (!on) ctx.setLineDash([5, 4]);
        ctx.strokeRect(bx, by, bw, bh);
        ctx.setLineDash([]);
        ctx.font = 'bold 11px "Space Grotesk"';
        const label = `${idx + 1}. ${item.category || 'item'}`;
        ctx.globalAlpha = on ? 1 : 0.45;
        ctx.fillStyle = col;
        ctx.fillRect(bx - 1, by - 18, ctx.measureText(label).width + 12, 18);
        ctx.fillStyle = '#1a0b06'; ctx.fillText(label, bx + 5, by - 5);
        ctx.globalAlpha = 1;
    });
}
function renderImageBase() {
    const ctx = uploadCanvas.getContext('2d');
    const { x, y, w, h } = uploadCanvas.renderCoords;
    ctx.clearRect(0, 0, uploadCanvas.width, uploadCanvas.height);
    ctx.drawImage(originalImage, x, y, w, h);
}

// ---- drawing interaction ----
function enterDraw() { drawMode = true; uploadCanvas.style.cursor = 'crosshair'; const b = document.getElementById('btn-draw'); if (b) b.classList.add('active'); setHint('Click + drag on the image to box a garment.'); }
function exitDraw() { drawMode = false; isDrawing = false; drawStartPx = null; if (uploadCanvas) uploadCanvas.style.cursor = 'default'; const b = document.getElementById('btn-draw'); if (b) b.classList.remove('active'); }
function setHint(t) { const h = document.getElementById('draw-hint'); if (h) h.textContent = t; }
function evPx(e) { const r = uploadCanvas.getBoundingClientRect(); return { x: (e.clientX - r.left) * (uploadCanvas.width / r.width), y: (e.clientY - r.top) * (uploadCanvas.height / r.height) }; }
function pxBox(p1, p2) {
    const rc = uploadCanvas.renderCoords; if (!rc) return null;
    const cl = v => Math.max(0, Math.min(1, v));
    const nx1 = cl((p1.x - rc.x) / rc.w), ny1 = cl((p1.y - rc.y) / rc.h), nx2 = cl((p2.x - rc.x) / rc.w), ny2 = cl((p2.y - rc.y) / rc.h);
    return [Math.min(ny1, ny2), Math.min(nx1, nx2), Math.max(ny1, ny2), Math.max(nx1, nx2)];
}
// Minimum box area (as a fraction of the image) to count as a deliberate drag
// rather than a stray tap.
const MIN_BOX_AREA = 0.01;

function bindDrawing() {
    // POINTER events, not mouse events. This bound only mousedown/mousemove/
    // mouseup/mouseleave, so on any touch device the user could upload a photo
    // and then never draw a box — which gates startSearch(), which gates
    // search. The whole app was unusable on a phone, not merely unpolished.
    // Pointer Events cover mouse, touch and stylus in one code path.
    uploadCanvas.addEventListener('pointerdown', e => {
        if (!drawMode) return;
        e.preventDefault();
        isDrawing = true;
        drawStartPx = evPx(e);
        // Keep receiving moves even if the finger slides outside the canvas.
        try { uploadCanvas.setPointerCapture(e.pointerId); } catch (err) { /* not fatal */ }
    });

    uploadCanvas.addEventListener('pointermove', e => {
        if (!drawMode || !isDrawing) return;
        e.preventDefault();
        const cur = evPx(e); drawBoxes();
        const ctx = uploadCanvas.getContext('2d');
        ctx.strokeStyle = '#00f2fe'; ctx.setLineDash([6, 4]); ctx.lineWidth = 2;
        ctx.strokeRect(drawStartPx.x, drawStartPx.y, cur.x - drawStartPx.x, cur.y - drawStartPx.y);
        ctx.setLineDash([]);
    });

    const finish = e => {
        if (!drawMode || !isDrawing) return;
        isDrawing = false;
        const box = pxBox(drawStartPx, evPx(e)); drawStartPx = null;
        try { uploadCanvas.releasePointerCapture(e.pointerId); } catch (err) { /* already released */ }
        if (!box) return;
        if ((box[2] - box[0]) * (box[3] - box[1]) < MIN_BOX_AREA) { drawBoxes(); return; }
        addRegion(box); exitDraw();
    };
    uploadCanvas.addEventListener('pointerup', finish);
    uploadCanvas.addEventListener('pointercancel', e => {
        // Touch interrupted (call, gesture, scroll takeover): abandon cleanly.
        if (isDrawing) { isDrawing = false; drawStartPx = null; drawBoxes(); }
    });

    // Keyboard path. A canvas drag is not operable without a pointer, so there
    // has to be a non-pointer way to create a region — Enter/Space adds a
    // centred box the user can then resize by editing, which is enough to reach
    // the preferences step and search.
    uploadCanvas.setAttribute('tabindex', '0');
    uploadCanvas.setAttribute('role', 'application');
    uploadCanvas.setAttribute('aria-label',
        'Your uploaded photo. Press Enter to add a garment region, then name it in the list below.');
    uploadCanvas.addEventListener('keydown', e => {
        if (e.key !== 'Enter' && e.key !== ' ') return;
        e.preventDefault();
        // A centred box covering the middle half of the image.
        addRegion([0.25, 0.25, 0.75, 0.75]);
        setHint('Region added. Name the garment below, or drag on the image to place it precisely.');
    });
}

// The canvas is sized from its container once, and the click-to-normalized
// coordinate maths in evPx()/pxBox() depends on that size. Without this, rotating
// a phone left a stale, mis-scaled canvas whose box coordinates were wrong.
let _resizeTimer = null;
window.addEventListener('resize', () => {
    if (!uploadCanvas || !originalImage) return;
    clearTimeout(_resizeTimer);
    _resizeTimer = setTimeout(renderImageToCanvas, 120);
});
window.addEventListener('orientationchange', () => {
    if (uploadCanvas && originalImage) setTimeout(renderImageToCanvas, 250);
});
function addRegion(box) {
    const id = decomposedItems.reduce((m, it) => Math.max(m, it.id), 0) + 1;
    decomposedItems.push({ id, category: "", color: "", fabric: "", gender: "Women", pattern: null, fit: null, sleeve: null, neckline: null, length: null, confidence: 1.0, bounding_box: box, manual: true });
    drawBoxes(); renderComponents();
    setTimeout(() => { const el = document.getElementById(`cat-${id}`); if (el) el.focus(); }, 40);
}
function removeRegion(id) { decomposedItems = decomposedItems.filter(it => it.id !== id); drawBoxes(); renderComponents(); }

function renderComponents() {
    const wrap = document.getElementById('components'); if (!wrap) return;
    if (!decomposedItems.length) {
        wrap.innerHTML = `<div class="editor-empty">No pieces yet — click <b>✏️ Draw region</b> and box a garment on the image.</div>`;
        const pb = document.getElementById('btn-prefs'); if (pb) pb.style.display = 'none';
        return;
    }
    // User-drawn pieces — label each with category / colour / gender; ✕ removes.
    // Each control gets a real <label>. These had placeholders only, which is not
    // an accessible name (and vanishes as soon as the user types), so a screen
    // reader announced three unlabelled fields per garment. The remove button's
    // only name was the ✕ glyph.
    wrap.innerHTML = decomposedItems.map((item, idx) => {
        const col = ITEM_COLORS[idx % ITEM_COLORS.length];
        const n = idx + 1;
        const name = item.category ? escapeHtml(item.category) : `piece ${n}`;
        return `<div class="editor-row" role="group" aria-label="Garment ${n}: ${name}" style="border-left-color:${col}">
            <span class="editor-row-label" aria-hidden="true">${n}</span>
            <label class="sr-only" for="cat-${item.id}">Garment ${n} category</label>
            <input class="editor-input cat" id="cat-${item.id}" value="${escapeHtml(item.category || '')}" placeholder="Category (e.g. Kurta Set)">
            <label class="sr-only" for="color-${item.id}">Garment ${n} colour</label>
            <input class="editor-input color" id="color-${item.id}" value="${escapeHtml(item.color || '')}" placeholder="Colour">
            <label class="sr-only" for="gender-${item.id}">Garment ${n} gender</label>
            <select class="editor-input gender" id="gender-${item.id}">
                <option ${item.gender === 'Women' ? 'selected' : ''}>Women</option>
                <option ${item.gender === 'Men' ? 'selected' : ''}>Men</option>
                <option ${item.gender === 'Unisex' ? 'selected' : ''}>Unisex</option>
            </select>
            <button class="editor-row-remove" type="button" id="remove-${item.id}"
                    aria-label="Remove garment ${n}${item.category ? ' (' + escapeHtml(item.category) + ')' : ''}">✕</button>
        </div>`;
    }).join('');
    decomposedItems.forEach(item => {
        // Bound here rather than via an inline onclick, which required
        // removeRegion to be a global and was inconsistent with the two
        // listeners attached to the same row immediately below.
        const rm = document.getElementById(`remove-${item.id}`);
        if (rm) rm.addEventListener('click', () => removeRegion(item.id));
        document.getElementById(`cat-${item.id}`).addEventListener('input', e => { item.category = e.target.value; drawBoxes(); });
        document.getElementById(`color-${item.id}`).addEventListener('input', e => item.color = e.target.value);
        document.getElementById(`gender-${item.id}`).addEventListener('change', e => item.gender = e.target.value);
    });
    const pb = document.getElementById('btn-prefs'); if (pb) pb.style.display = 'block';
}

// ---- kick off the search directly (prefs are conversational now) ----
function startSearch() {
    const chosen = decomposedItems.filter(i => i.checked !== false && (i.category || '').trim());
    if (!chosen.length) { agentSay("Draw a box around a piece and give it a category (like \u201cKurta Set\u201d or \u201cHeels\u201d) so I know what to hunt for."); return; }
    assistantMemory = freshMemory();   // a new search starts with fresh memory,
    memorySeeded = false;              // seeded again from this search's hint
    runSearch();
}

// The free-text hint sent with a search. Newest budget (prefs.budgetText) first:
// if typed text still holds an older budget of the same kind ("under 2000", then
// "under 1500"), the backend's parser takes the first one it finds.
function searchHint() {
    return [prefs.budgetText, prefs.colorNote, ...hintParts].filter(Boolean).join('. ').trim();
}

// ---- search + streaming ----
async function runSearch(onlyIds = null) {   // onlyIds: rerun just these pieces
    if (flowState === 'searching') return;
    flowState = 'searching';
    searchEnded = false;
    const mySeq = ++searchSeq;
    const pieces = decomposedItems.filter(i => i.checked !== false && (i.category || '').trim()
        && (!onlyIds || onlyIds.includes(i.id)));
    // Drop results that are about to be replaced, so the assistant never sees them.
    if (onlyIds) onlyIds.forEach(id => delete lastResults[id]);
    else lastResults = {};
    // Each search gets fresh agent timelines. Old steps lose their ids, otherwise
    // agent-step-<item>-<n> from an earlier search would be found and reused.
    Object.keys(agentTimelines).forEach(k => delete agentTimelines[k]);
    document.querySelectorAll('.agent-step[id]').forEach(e => e.removeAttribute('id'));
    document.querySelectorAll('.refine-chips button').forEach(b => b.disabled = true);
    const summary = `Searching for ${pieces.length} piece${pieces.length > 1 ? 's' : ''}` +
        (prefs.budgetText ? `, ${prefs.budgetText}` : '') +
        `, ${prefs.count} option${prefs.count > 1 ? 's' : ''} each — across ${MARKETPLACES.length || 6} marketplaces. Sit tight, this takes a moment ⏳`;
    agentSay(summary);
    startTracker();
    typingOn();

    const hint = searchHint();
    const items = pieces.map(i => ({
        id: i.id, category: i.category, color: i.color || '', fabric: i.fabric || null,
        gender: i.gender || 'Women', pattern: i.pattern, fit: i.fit, sleeve: i.sleeve,
        length: i.length, neckline: i.neckline, keywords: i.keywords || null, confidence: 1.0,
        bounding_box: i.bounding_box || null
    }));

    const fd = new FormData();
    if (uploadedFile) fd.append('image', uploadedFile);
    fd.append('threshold', '0.9');
    fd.append('items', JSON.stringify(items));
    fd.append('results_per_item', String(prefs.count));
    if (prefs.strategy) fd.append('strategy', prefs.strategy);
    if (hint) fd.append('hint', hint);

    try {
        const resp = await fetch('/api/search/stream', { method: 'POST', body: fd });
        if (!resp.ok) {
            const msg = await errorDetail(resp);
            if (mySeq === searchSeq) endSearch(msg);
            return;
        }
        const reader = resp.body.getReader(); const dec = new TextDecoder('utf-8'); let buf = '';
        while (true) {
            const { value, done } = await reader.read();
            if (mySeq !== searchSeq) { reader.cancel(); return; }
            if (done) break;
            buf += dec.decode(value, { stream: true });
            const lines = buf.split('\n'); buf = lines.pop();
            for (const ln of lines) {
                const t = ln.trim();
                if (t.startsWith('data: ')) { try { handleEvent(JSON.parse(t.slice(6))); } catch (err) { console.error(err); } }
            }
        }
        endSearch('The connection closed before the search finished.');
    } catch (err) {
        console.error(err);
        if (mySeq === searchSeq) endSearch('Lost connection to the server — is it still running?');
    }
}

function endSearch(message) {          // idempotent: one ending per search
    if (searchEnded) return;
    searchEnded = true;
    stopTracker(message ? 'failed' : 'done');
    typingOff();
    flowState = 'done';                // typing again reruns the same pieces
    if (message) agentSay(`⚠️ ${escapeHtml(/[.!?]$/.test(message) ? message : message + '.')} Want to try again?`);
    if (Object.keys(lastResults).length) refineChips();
    newSearchButton();
}

// ---- step tracker: one "Search progress" card per search ----
const STEPS = ['Prepare crops', 'Search marketplaces', 'Rank', 'Verify', 'Done'];
const STATE_TEXT = { pending: '', active: 'in progress…', done: '✓ done', skipped: 'skipped', failed: 'stopped' };
let tracker = null;   // the running search's tracker, or null when none is running

function startTracker() {
    stopTracker();
    const row = document.createElement('div');
    row.className = 'msg agent tracker-row';
    row.innerHTML = `<span class="avatar">S</span><div class="bubble tracker">
        <div class="tracker-head"><b>Search progress</b> <span class="tracker-time">0s</span></div>
        <ol class="tracker-steps">${STEPS.map(s => `<li>${s} <span class="tracker-state"></span></li>`).join('')}</ol>
        <ul class="tracker-pieces"></ul></div>`;
    chatLog.appendChild(row);
    const started = Date.now();
    const timeEl = row.querySelector('.tracker-time');
    const tick = () => { timeEl.textContent = `${Math.floor((Date.now() - started) / 1000)}s`; };
    tracker = { row, tick, current: 0, seen: new Set([0]), pieces: {}, failed: false, timer: setInterval(tick, 1000) };
    renderTracker();
    scrollDown();
}

// Any step reached at some point shows "done"; an unreached one is "skipped" if
// the search has moved past it, else "pending".
function renderTracker() {
    const { current, seen, failed } = tracker;
    tracker.row.querySelectorAll('.tracker-steps li').forEach((li, i) => {
        const st = i === current ? (failed ? 'failed' : i === 4 ? 'done' : 'active')
                 : seen.has(i) ? 'done' : i > current ? 'pending' : 'skipped';
        li.className = st;
        li.querySelector('.tracker-state').textContent = STATE_TEXT[st];
    });
}

// Each round is Search -> Rank -> Verify, so a new round moves the step back to Search.
// With several pieces it shows the stage most recently reported by any of them.
function setStage(i) {
    if (!tracker) return;
    tracker.seen.add(i);
    tracker.current = i;
    renderTracker();
}

// One line per piece (keyed by item id), showing its latest status.
function trackPiece(id, text) {
    if (!tracker) return;
    let li = tracker.pieces[id];
    if (!li) {
        li = tracker.pieces[id] = document.createElement('li');
        tracker.row.querySelector('.tracker-pieces').appendChild(li);
    }
    li.textContent = text;   // textContent: server text is never parsed as HTML
}

// outcome: 'done', 'failed', or nothing (just stop the clock).
function stopTracker(outcome) {
    if (!tracker) return;
    clearInterval(tracker.timer);
    tracker.tick();
    if (outcome === 'done') setStage(4);
    if (outcome === 'failed') { tracker.failed = true; renderTracker(); }
    tracker = null;
}

async function errorDetail(resp) {
    try {
        const body = await resp.json();
        if (typeof body.detail === 'string') return body.detail;
        if (Array.isArray(body.detail) && body.detail[0] && body.detail[0].msg) return body.detail[0].msg;
    } catch (_) { /* not JSON */ }
    return `Server error (${resp.status}).`;
}

// ============================================================
// Agent reasoning timeline
//
// The agent policy chooses each query from what the previous round returned. All
// of that used to happen invisibly: a viewer saw the same result cards whichever
// policy ran, with no way to tell a decision had been made. These renderers turn
// the structured `agent_step` events into a live trace — which is the whole point
// of the agent being there.
// ============================================================
const agentTimelines = {};   // item_id -> container element

function agentTimeline(itemId, category) {
    if (agentTimelines[itemId]) return agentTimelines[itemId];
    const row = document.createElement('div');
    row.className = 'msg agent';
    row.innerHTML = `<span class="avatar">S</span>
        <div class="bubble agent-trace">
            <div class="agent-trace-head">
                <span class="agent-trace-title">🧠 Deciding how to search for <b>${escapeHtml(category || 'this piece')}</b></span>
                <span class="agent-trace-budget" data-budget></span>
            </div>
            <ol class="agent-steps" data-steps></ol>
        </div>`;
    chatLog.appendChild(row);
    agentTimelines[itemId] = row.querySelector('.agent-trace');
    scrollDown();
    return agentTimelines[itemId];
}

const ACTION_LABEL = {
    plan: 'Planning',
    search_marketplaces: 'Text search',
    search_by_image: 'Reverse-image search',
    diagnose_top_matches: 'Critic',
    finish: 'Stopping',
};

function renderAgentStep(itemId, category, step) {
    const tl = agentTimeline(itemId, category);
    const steps = tl.querySelector('[data-steps]');
    const budgetEl = tl.querySelector('[data-budget]');

    if (step.searches_allowed) {
        const used = step.searches_used || 0;
        budgetEl.textContent = `${used}/${step.searches_allowed} searches used`;
    }

    if (step.action === 'plan') {
        budgetEl.title = `Model: ${step.model || 'unknown'}`;
        return;
    }

    const id = `agent-step-${itemId}-${step.step}`;
    let li = document.getElementById(id);

    // "start" opens the step; "result" fills in what came back. Two phases so the
    // user sees the DECISION before the outcome, which is the interesting order.
    if (step.phase === 'start') {
        if (li) return;
        li = document.createElement('li');
        li.id = id;
        li.className = 'agent-step pending';
        const what = step.action === 'search_by_image'
            ? 'searching our own image index'
            : `searching <code>${escapeHtml(step.query || '')}</code>`;
        const where = (step.marketplaces && step.marketplaces.length)
            ? ` on ${escapeHtml(step.marketplaces.join(', '))}` : '';
        li.innerHTML = `
            <div class="agent-step-action"><b>${escapeHtml(ACTION_LABEL[step.action] || step.action)}</b> — ${what}${where}</div>
            ${step.rationale ? `<div class="agent-step-why">“${escapeHtml(step.rationale)}”</div>` : ''}
            <div class="agent-step-result" data-result><span class="agent-step-spinner">searching…</span></div>`;
        steps.appendChild(li);
        scrollDown();
        return;
    }

    // phase === 'result'
    if (step.action === 'finish') {
        li = document.createElement('li');
        li.className = 'agent-step done finish';
        li.innerHTML = `<div class="agent-step-action"><b>Stopped</b> — ${escapeHtml(step.reason || '')}</div>`;
        steps.appendChild(li);
        scrollDown();
        return;
    }
    // The critic has no "start" phase — it arrives as one finished step.
    if (step.action === 'diagnose_top_matches') {
        li = document.createElement('li');
        li.className = 'agent-step done';
        li.innerHTML = `<div class="agent-step-action"><b>Critic</b> — ${escapeHtml(step.reason || '')}: ${escapeHtml(step.explanation || '')}</div>`
            + (step.rationale ? `<div class="agent-step-why">“${escapeHtml(step.rationale)}”</div>` : '');
        steps.appendChild(li);
        scrollDown();
        return;
    }
    if (!li) return;
    li.classList.remove('pending');
    li.classList.add('done');
    const res = li.querySelector('[data-result]');
    const d = step.dropped || {};
    const bits = [];
    if (step.new_candidates != null) bits.push(`<b>+${step.new_candidates}</b> new candidates`);
    if (step.best_pct) bits.push(`best now <b>${step.best_pct}%</b>`);
    // Surface the diagnosis the model is about to reason over.
    const diag = [];
    if (d.wrong_category) diag.push(`${d.wrong_category} wrong category`);
    if (d.wrong_gender) diag.push(`${d.wrong_gender} wrong gender`);
    if (d.already_seen) diag.push(`${d.already_seen} already seen`);
    // colour === 0 only means a genuinely assessed mismatch: unassessable colour displays 0.5 (fars.py :503-504).
    if (step.sub_scores && step.sub_scores.colour === 0)
        diag.push('colour not matching');
    res.innerHTML = `<span class="agent-step-out">${bits.join(' · ') || 'no new candidates'}</span>`
        + (diag.length ? `<span class="agent-step-diag">${escapeHtml(diag.join(' · '))}</span>` : '');
    scrollDown();
}

function handleEvent(evt) {
    const { event, data } = evt;
    if (event === 'worker_spawned') {
        setStage(1);
        trackPiece(data.item_id, `${data.category}: searching…`);
    } else if (event === 'worker_update') {
        const m = data.message || '';
        // Planner-level notices (e.g. "Search hit the 60s time limit") have no worker_id.
        if (data.worker_id == null) {
            if (m) trackPiece('planner', m);
            return;
        }
        const step = { search: 1, rank: 2, verify: 3 }[data.stage];   // worker.py log(stage=...)
        if (step) setStage(step);
        if (m) trackPiece(data.worker_id, `${data.category || ''}: ${m}`);
        // Structured agent decisions also get their own timeline.
        if (data.agent_step) {
            typingOff();
            renderAgentStep(data.worker_id, data.category, data.agent_step);
        }
    } else if (event === 'worker_finished') {
        typingOff();
        const matches = (data.matches && data.matches.length) ? data.matches : (data.match ? [data.match] : []);
        trackPiece(data.item_id, `${data.category}: ` +
            (data.error ? 'failed' : matches.length ? `✓ ${matches.length} option${matches.length > 1 ? 's' : ''}` :'no confident match'));
        if (matches.length) {
            lastResults[data.item_id] = { category: data.category, matches, query_crop: data.query_crop,
                                          strategy: data.strategy, trace: data.agent_trace };
            agentSay(`✅ <b>${escapeHtml(data.category)}</b> — ${matches.length} option${matches.length > 1 ? 's' : ''} for you:`);
            renderProductGroup(data.item_id, data.category, matches, data.query_crop, chatLog,
                               { strategy: data.strategy, trace: data.agent_trace });
        } else {
            agentSay(`Couldn't find a confident match for <b>${escapeHtml(data.category)}</b> this time.`);
        }
    } else if (event === 'finished') {
        if (searchEnded) return;
        const found = data && data.matches
            ? Object.values(data.matches).filter(Boolean).length : null;
        if (found === 0) {
            agentSay("😔 I couldn't find matches this time — the marketplaces were slow or rate-limited. Give it another try in a minute, or loosen the description.");
        } else if (data && data.partial) {
            agentSay("⏱️ I ran out of time before finishing every search — the results above are the best I found so far. Want to try again for more?");
        } else {
            agentSay("That's your haul ✨ Tap a chip below or just tell me — like <i>“same but under ₹1000”</i>, <i>“in blue”</i> or <i>“why is #2 below #1?”</i>. Or start fresh below.");
        }
        endSearch();
    } else if (event === 'error') {
        endSearch((data && data.message) || 'Search failed.');
    }
}

function newSearchButton() {
    const c = card(`<button class="btn btn-primary" id="btn-new" type="button">＋ New search</button>`);
    c.querySelector('#btn-new').addEventListener('click', e => {
        e.preventDefault();
        e.currentTarget.disabled = true;   // one reset per button — no bubble spam
        resetChat();
    });
}
function resetChat() {
    searchSeq++; typingOff();          // silence any search still streaming
    stopTracker('failed');
    retireInteractiveCards();
    uploadedFile = null; originalImage = null; decomposedItems = []; uploadCanvas = null;
    drawMode = false; isDrawing = false; drawStartPx = null;
    hintParts.length = 0; prefs.budgetText = ''; prefs.colorNote = ''; prefs.count = 3;
    // prefs.strategy is left alone: the Ladder/Agent toggle owns it.
    lastResults = {}; assistantMemory = freshMemory(); memorySeeded = false;
    Object.keys(agentTimelines).forEach(k => delete agentTimelines[k]);
    flowState = 'await_input';
    agentSay("Fresh start! Drop another outfit photo and let's find it 👀");
}

// ---- client crop fallback ----
function cropImageSlice(bbox) {
    if (!originalImage || !bbox) return null;
    const [ymin, xmin, ymax, xmax] = bbox, w = originalImage.width, h = originalImage.height;
    const cv = document.createElement('canvas'); cv.width = 120; cv.height = 120;
    cv.getContext('2d').drawImage(originalImage, xmin * w, ymin * h, (xmax - xmin) * w, (ymax - ymin) * h, 0, 0, 120, 120);
    return cv.toDataURL('image/jpeg', 0.85);
}

// ---- results rendering (multi-option group) ----

// Everything below renders data SCRAPED FROM THIRD-PARTY MARKETPLACES. It is
// untrusted input, and it was being interpolated into HTML unescaped in the
// places that mattered most: `href="${p.url}"` with no escaping and no scheme
// check (a `javascript:` URL, or a quote breaking out of the attribute, was a
// stored-XSS path), plus p.image_url into src and p.marketplace into a class and
// a style. Note the asymmetry that gave it away: p.title on the SAME LINE as the
// raw p.image_url was escaped, so this was an oversight rather than a policy.

// Only ABSOLUTE http/https may reach an href or src. Anything else —
// javascript:, data:, vbscript:, empty, or unparseable — collapses to '#'.
//
// The absolute requirement is load-bearing, not pedantry. This previously parsed
// with `new URL(str, window.location.origin)`, so an EMPTY image_url resolved to
// our own homepage: it passed the http check, rendered an <img> pointing at the
// app itself, and — worse — made `hasImg` true, silently defeating the
// incomplete-listing warning it was supposed to trigger. `null` and `undefined`
// became "/null" and "/undefined" the same way. Marketplace URLs are always
// absolute, so anything relative is a bug rather than a value to rescue.
function safeUrl(u) {
    const raw = String(u ?? '').trim();
    if (!raw || !/^https?:\/\//i.test(raw)) return '#';
    try {
        const parsed = new URL(raw);
        if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return '#';
        return escapeHtml(parsed.href);
    } catch (e) {
        return '#';
    }
}

// For values interpolated into a class name or a CSS colour. Strips anything
// that could terminate the attribute or inject a declaration.
function safeToken(s) {
    return String(s || '').replace(/[^a-zA-Z0-9_-]/g, '').toLowerCase();
}

// Image src, which additionally has to allow the base64 crop data URLs the
// planner sends back (`data:image/jpeg;base64,...`). Restricted to image types
// so `data:text/html,...` can't slip through.
function safeImageSrc(u) {
    const s = String(u || '');
    if (/^data:image\/(jpeg|jpg|png|webp|gif|avif);base64,[A-Za-z0-9+/=]+$/.test(s)) {
        return s;
    }
    return safeUrl(s);
}

// "Why this match": the FARS score split into its parts.
// [key, label, weight %, assessable-flag key]. Weights mirror fars.py W_* (:19-25).
const FARS_ROWS = [['visual', 'Visual', 35, null], ['color', 'Colour', 20, 'color_assessable'],
    ['fabric', 'Fabric', 15, 'fabric_assessable'], ['pattern', 'Pattern', 10, 'pattern_assessable'],
    ['fit', 'Fit', 10, 'fit_assessable'], ['price', 'Price', 5, 'price_assessable'],
    ['availability', 'In stock', 5, null]];
// A 0..1 score as a whole percent, clamped to 0..100; anything non-numeric becomes 0.
// Rounds down, like the backend's int(score * 100), so ring, rows and explanation agree.
const pct = v => Math.max(0, Math.min(100, Math.floor(Number(v) * 100) || 0));

// Only constant labels and numbers from pct() go into the HTML, so nothing here needs escaping.
function farsBreakdownHtml(s) {
    if (!s) return '';
    const rows = FARS_ROWS.map(([k, label, w, flag]) => {
        if (flag && s[flag] === false) {   // FARS left this part out of the total
            return `<li class="fars-na"><span>${label}</span><span class="fars-w">${w}%</span><span class="fars-na-text">not assessable</span></li>`;
        }
        return `<li><span>${label}</span><span class="fars-w">${w}%</span><span class="fars-bar" aria-hidden="true"><span style="width:${pct(s[k])}%"></span></span><span>${pct(s[k])}%</span></li>`;
    }).join('');
    return `<details class="fars"><summary>Why this match</summary><ul class="fars-rows">${rows}</ul>
        <p class="fars-note">Total ${pct(s.total)}% = weighted average of the assessable rows only.</p></details>`;
}

function optionCardHtml(m) {
    const p = m.product, dash = 176, offset = dash * (1 - m.fars_score);
    const label = m.label || "Option", lc = LABEL_COLORS[label] || "#ff9a3d";
    const imgUrl = safeUrl(p.image_url);
    const hasImg = imgUrl !== '#';
    const hasPrice = Number(p.price) > 0;
    const img = hasImg
        ? `<img src="${imgUrl}" alt="${escapeHtml(p.title)}" loading="lazy" onerror="this.parentElement.innerHTML='<div class=\\'img-missing\\'>Image unavailable</div>'">`
        : `<div class="img-missing">No photo</div>`;
    const price = hasPrice ? `₹${Number(p.price).toLocaleString('en-IN')}` : 'Price on site';
    // A listing we couldn't fully read gets an explicit note instead of a blank
    // tile with a bare "—". The backend now prefers complete listings for every
    // slot, so this should be rare — but when a marketplace bot-walls its own
    // product pages (Meesho answers 403 to the HTTP client) we still can't fill
    // these in, and saying so is better than looking broken.
    const missing = [!hasImg && 'photo', !hasPrice && 'price'].filter(Boolean);
    const incompleteNote = missing.length
        ? `<div class="option-incomplete">⚠️ Couldn't read the ${missing.join(' or ')} for this listing — open it on ${escapeHtml(p.marketplace)} to check.</div>`
        : '';
    return `<div class="option-row${missing.length ? ' option-row-incomplete' : ''}">
        <div class="option-thumb">${img}</div>
        <div class="option-body">
            <div class="option-top">
                <span class="option-label" style="color:${lc};border-color:${lc}55;background:${lc}14;">${escapeHtml(label)}</span>
                <span class="mkt-tag ${safeToken(p.marketplace)}">${escapeHtml(p.marketplace)}</span>
                <span class="option-price${hasPrice ? '' : ' option-price-unknown'}">${price}</span>
            </div>
            ${incompleteNote}
            <div class="brand-text">${escapeHtml(p.brand)}</div>
            <h3 class="option-title">${escapeHtml(p.title)}</h3>
            <p class="option-exp">${escapeHtml(m.explanation || '')}</p>
            ${farsBreakdownHtml(m.sub_scores)}
        </div>
        <div class="option-aside">
            <div class="score-pie-container" style="width:52px;height:52px;">
                <svg class="score-pie-svg" width="52" height="52" viewBox="0 0 68 68">
                    <circle class="score-bg-circle" cx="34" cy="34" r="28"/>
                    <circle class="score-progress-circle" cx="34" cy="34" r="28" stroke-dasharray="${dash}" stroke-dashoffset="${offset}"/>
                </svg>
                <div class="score-text" style="font-size:0.8rem;">${pct(m.fars_score)}%</div>
            </div>
            <a href="${safeUrl(p.url)}" target="_blank" rel="noopener noreferrer"
               class="btn btn-buy option-buy">Buy</a>
        </div>
    </div>`;
}
// "How I searched" — a collapsed summary of the retrieval policy attached to the
// results. Names the policy honestly, including when the agent had to hand over
// to the deterministic ladder, so the UI never implies more autonomy than ran.
const STRATEGY_LABEL = {
    'ladder': 'Deterministic query ladder',
    'agent': 'Agent chose each search',
    'agent+ladder-fallback': 'Agent started, fell back to the query ladder',
};

function strategySummaryHtml(strategy, trace) {
    if (!strategy) return '';
    const label = STRATEGY_LABEL[strategy] || strategy;
    const searches = (trace || []).filter(t => (t.action || '').startsWith('search'));
    const rows = (trace || []).map(t => {
        if ((t.action || '').startsWith('search')) {
            const what = t.action === 'search_by_image'
                ? '<i>reverse-image search</i>'
                : `<code>${escapeHtml(t.query || '')}</code>`;
            const where = (t.marketplaces && t.marketplaces.length)
                ? ` <span class="dim">on ${escapeHtml(t.marketplaces.join(', '))}</span>` : '';
            return `<li><div>${what}${where}</div>
                ${t.rationale ? `<div class="agent-step-why">“${escapeHtml(t.rationale)}”</div>` : ''}
                <div class="agent-step-out">+${t.new_candidates ?? 0} candidates${t.best_pct ? ` · best ${t.best_pct}%` : ''}</div></li>`;
        }
        if (t.action === 'diagnose_top_matches') {
            return `<li><div><b>Critic</b> — ${escapeHtml(t.reason || 'unavailable')}${t.explanation ? `: ${escapeHtml(t.explanation)}` : ''}</div></li>`;
        }
        return `<li><div><b>Stopped</b> — ${escapeHtml(t.reason || '')}</div></li>`;
    }).join('');

    return `<details class="strategy-summary">
        <summary>🧠 How I searched — <b>${escapeHtml(label)}</b>${searches.length ? ` (${searches.length} search${searches.length > 1 ? 'es' : ''})` : ''}</summary>
        ${rows ? `<ol class="agent-steps compact">${rows}</ol>`
                : `<p class="agent-step-why">Queries were fixed in advance rather than chosen from results.</p>`}
    </details>`;
}

function renderProductGroup(itemId, category, matches, serverCrop, container, meta) {
    const itemConfig = decomposedItems.find(i => parseInt(i.id) === parseInt(itemId));
    const cropUrl = serverCrop || cropImageSlice(itemConfig ? itemConfig.bounding_box : null);
    const col = ITEM_COLORS[parseInt(itemId) % ITEM_COLORS.length];
    const wrap = document.createElement('div');
    wrap.className = 'msg agent wide';
    wrap.innerHTML = `<span class="avatar">S</span><div class="bubble result-bubble">
        <div class="match-card">
            <div class="match-query-visual" style="border-color:${col}30">
                <span class="visual-label">Your item</span>
                <div class="crop-preview-container" style="border-color:${col}">
                    ${cropUrl ? `<img src="${safeImageSrc(cropUrl)}" alt="Cropped ${escapeHtml(category)} from your photo">` : `<div class="img-missing">No crop</div>`}
                </div>
                <span class="item-badge" style="background:${col}15;border-color:${col}30;color:${col}">${escapeHtml(category)}</span>
            </div>
            <div class="match-options">${matches.map(optionCardHtml).join('')}</div>
        </div>
        ${strategySummaryHtml(meta && meta.strategy, meta && meta.trace)}
    </div>`;
    (container || chatLog).appendChild(wrap);
    scrollDown();
}

// ---- boot ---- (chat greets when the user enters via the hero CTA)
