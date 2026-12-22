import * as ort from "./vendor/ort/ort.wasm.min.mjs";
import * as ml from "./ml.js";

ort.env.wasm.wasmPaths = new URL("./vendor/ort/", import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const $ = (s, el = document) => el.querySelector(s);
const cap = (t) => String(t).charAt(0).toUpperCase() + String(t).slice(1);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const rm = (x) => {
  const v = Math.round(Math.abs(x) * 100) / 100;
  return (x < -0.004 ? "−" : "") + "RM" + v.toLocaleString("en-MY", { minimumFractionDigits: Number.isInteger(v) ? 0 : 2, maximumFractionDigits: 2 });
};
const pc = (x) => `${Math.round(x * 100)}%`;
const getJSON = async (u) => { const r = await fetch(u); if (!r.ok) throw new Error(`${u}: HTTP ${r.status}`); return r.json(); };
const getBuf = async (u) => { const r = await fetch(u); if (!r.ok) throw new Error(`${u}: HTTP ${r.status}`); return r.arrayBuffer(); };
const sha16 = async (buf) => [...new Uint8Array(await crypto.subtle.digest("SHA-256", buf))].slice(0, 8).map((b) => b.toString(16).padStart(2, "0")).join("");
const tick = () => new Promise((r) => setTimeout(r, 30));

const SPONSOR = "Demo Sponsor (fictional)", CLINIC = "partner clinic (simulated)", POOL0 = 1000, KEY = "careledger-demo-v2";
const SPECIES = { 1: "Dog", 2: "Cat" }, SEX = { 1: "Male", 2: "Female", 3: "Group" };
const YN = { 1: "Yes", 2: "No", 3: "Not sure" }, HEALTH = { 1: "Healthy", 2: "Minor injury", 3: "Serious injury" };

let core, dup, S = loadState(), prefill = null, api = null, PICKS = new Set(); // PICKS = appeals the Sponsor Pro pool doubles now // api = { sitekey } when the Worker answers; null = static-only demo

function loadState() { try { return JSON.parse(localStorage.getItem(KEY)) || freshState(); } catch { return freshState(); } }
function freshState() { return { ledger: [], funds: {}, pool: POOL0, mine: [], seeded: false, pro: null }; }
function save() { try { localStorage.setItem(KEY, JSON.stringify(S)); } catch { /* storage full: demo keeps working in memory */ } }

// ---------- data ----------
async function loadCore() {
  const [, labels, seed, policy, specBuf] = await Promise.all([loadApi(), getJSON("data/labels.json"), getJSON("data/appeals_seed.json"),
    getJSON("models/policy.json"), getBuf("models/ml2_photo.json")]);
  const spec = JSON.parse(new TextDecoder().decode(specBuf));
  seed.forEach((a) => { a.items = ml.appealItems(a); a.photo = `data/photos/${a.id}.jpg`; });
  core = { labels, seed, policy, spec, breed: new Map(labels.breeds.map(([id, t, n]) => [id, n])), state: new Map(labels.states) };
  sha16(specBuf).then((h) => { $("#fp").innerHTML = `waiting-time model <code>${h}</code> ${h === policy.sha256["ml2_photo.json"].slice(0, 16) ? "(matches the notebook export)" : "(<b>does not match</b>)"} · photo model <code>${policy.sha256["dinov2_small_w8.onnx"].slice(0, 16)}</code>`; });
  if (!S.seeded) { seedEarlierGifts(); S.seeded = true; save(); }
}

async function ensureDup(status) {
  if (dup) return dup;
  const say = (t) => status && (status.textContent = t);
  say("Downloading the photo model and the listing index (about 40 MB, once per visit)…");
  const [sess, meta, g8, gs, tg, idf, tbin] = await Promise.all([
    ort.InferenceSession.create("models/dinov2_small_w8.onnx", { executionProviders: ["wasm"], graphOptimizationLevel: "all" }),
    getJSON("data/gallery_meta.json"), getBuf("data/gallery_img.bin"), getBuf("data/gallery_scale.bin"),
    getJSON("data/text_gallery.json"), getJSON("models/text_idf.json"), getBuf("data/text_index.bin")]);
  say("Indexing 16,836 descriptions…");
  await tick();
  const voc = ml.makeVocab(idf), tix = await ml.textIndexFromWords(tbin, voc.idf.length);
  dup = { sess, gpet: meta.pet, gph: meta.phash.map(ml.hexToU32), g8: new Int8Array(g8), gscale: new Float32Array(gs),
    voc, tpet: tg.pet, tnorm: Float64Array.from(tg.norm), tix };
  say("");
  return dup;
}

// ---------- write gate (Worker: Turnstile bot check, rate limits, caps) ----------
// The server is the gate; the browser only fetches a token and shows the answer. If the Worker is unreachable or the
// platform returns its own error (for example Cloudflare 1027 after the free quota), the demo keeps working locally.
async function loadApi() {
  try { const r = await fetch("api/config"); if (r.ok && (r.headers.get("content-type") || "").includes("json")) api = await r.json(); } catch { /* static host */ }
}
let tsScript;
function getToken(box) {
  tsScript ||= new Promise((ok, no) => { const s = document.createElement("script"); s.src = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit"; s.onload = ok; s.onerror = () => no(new Error("bot check unavailable")); document.head.append(s); });
  // A widget that neither answers nor errors (blocked network, automated browser) must not freeze the form: give up after 20 s.
  return tsScript.then(() => new Promise((ok, no) => { setTimeout(() => no(new Error("bot check timed out")), 20000); box.replaceChildren(); window.turnstile.render(box, { sitekey: api.sitekey, appearance: "interaction-only", callback: ok, "error-callback": () => no(new Error("bot check failed")) }); }));
}
const WHY = { rate_limited: "Too many attempts from this device. Wait a minute and try again.", bot_check_failed: "The bot check did not pass. Reload the page and try again.",
  invalid_amount: "The server rejected that amount.", daily_limit: "The daily limit for new appeals from this connection is used up. Try again tomorrow." };
async function guard(kind, box, payload) {
  if (!api) return { ok: true };
  let token;
  try { token = await getToken(box); } catch { return { ok: true }; }
  try {
    S.actor ||= crypto.randomUUID(); save();
    const r = await fetch(`api/${kind}`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ ...payload, token, actor: S.actor, idem: crypto.randomUUID() }) });
    const b = await r.json().catch(() => null);
    if (r.ok && b?.ok) return b;
    if (b?.error && r.status < 500) return { ok: false, why: WHY[b.error] || "The server refused this request." };
  } catch { /* network error: fall through */ }
  return { ok: true };
}

// ---------- money ----------
const fundsOf = (id) => (S.funds[id] ||= {});
const funded = (a, it) => fundsOf(a.id)[it.key] || 0;
const raised = (a) => a.items.reduce((s, it) => s + Math.min(funded(a, it), it.price), 0);
const total = (a) => a.items.reduce((s, it) => s + it.price, 0);
const log = (e) => S.ledger.push({ t: Date.now(), ...e });

function allocate(a, firstKey, amount) {
  const order = [...a.items.filter((i) => i.key === firstKey), ...a.items.filter((i) => i.key !== firstKey)];
  let left = amount;
  for (const it of order) {
    const room = it.price - funded(a, it), take = Math.min(room, left);
    if (take <= 0) continue;
    fundsOf(a.id)[it.key] = funded(a, it) + take;
    left -= take;
    if (funded(a, it) >= it.price - 1e-9) {
      log({ kind: "invoice", pet: a.id, name: a.Name, item: it.label, amount: it.price, note: `Invoice from ${CLINIC} matched to the funded item` });
      log({ kind: "payout", pet: a.id, name: a.Name, item: it.label, amount: -it.price, note: `Paid to ${CLINIC} against the invoice` });
    }
  }
  if (left > 1e-9) { fundsOf(a.id).__spare = (fundsOf(a.id).__spare || 0) + left; log({ kind: "spare", pet: a.id, name: a.Name, amount: left, note: "All items funded: kept for this pet's next vet visit" }); }
}

function quote(a, gift, tipPct, serverMatch) {
  const tip = Math.round(gift * tipPct) / 100, fee = core.policy.fees.card_pct * (gift + tip) + core.policy.fees.card_fixed;
  const mf = matchFor(a), match = serverMatch ?? (mf ? Math.min(gift, mf.left) : 0);
  return { gift, tip, fee, net: gift - fee, match, toCare: gift - fee + match, charged: gift + tip };
}

function seedEarlierGifts() {
  core.seed.forEach((a, i) => {
    if (i % 3 || !a.items.length) return;
    const it = a.items[0], q = quote(a, Math.max(10, Math.round(it.price * 0.4)), 0);
    log({ kind: "gift", pet: a.id, name: a.Name, item: it.label, amount: q.gift, note: "Earlier donor (simulated)" });
    log({ kind: "fee", pet: a.id, name: a.Name, amount: -q.fee, note: "Card fee 3% + RM1 (Stripe Malaysia list price)" });
    if (q.match) { S.pool -= q.match; log({ kind: "match", pet: a.id, name: a.Name, item: it.label, amount: q.match, note: `${SPONSOR}: gift doubled` }); }
    allocate(a, it.key, q.toCare);
  });
}

// ---------- Sponsor Pro: a paid option for businesses (simulated payment) ----------
const segName = (g) => `${g.type === 1 ? "dogs" : "cats"} in ${core.state.get(g.state) || g.state}`;
const proSeg = () => S.pro && core.policy.premium.segments.find((g) => g.type === S.pro.type && g.state === S.pro.state);
function proPicks() { // notebook 03 section 12: rank the segment's open appeals with a photo, top share, at most 3 per rescuer
  if (!S.pro) return new Set();
  const B = core.policy.badge, out = new Set(), cnt = {};
  const pool = allAppeals().filter((a) => a.items.length && a.photo && Number(a.Type) === S.pro.type && Number(a.State) === S.pro.state).sort((x, y) => y.p - x.p);
  const n = Math.max(1, Math.round(B.share_of_appeals * pool.length));
  for (const a of pool) {
    if (out.size >= n) break;
    const r = a.rescuer || "you";
    if ((cnt[r] || 0) < B.cap_per_rescuer) { out.add(a.id); cnt[r] = (cnt[r] || 0) + 1; }
  }
  return out;
}
function matchFor(a) { // a Sponsor Pro pays first for the pets it targets; otherwise the free national pool, if the pet has its badge
  if (a.status === "held") return null;
  if (S.pro && S.pro.pool > 0 && PICKS.has(a.id)) return { by: S.pro.name, left: S.pro.pool, pro: true };
  if (a.badge && S.pool > 0) return { by: SPONSOR, left: S.pool, pro: false };
  return null;
}
const tagOf = (a) => PICKS.has(a.id) ? `<span class="tag pro">Doubled by ${esc(S.pro.name)}</span>` : a.badge ? '<span class="tag badge">Gifts doubled</span>' : "";

// ---------- views ----------
const allAppeals = () => [...S.mine.filter((m) => m.status === "open"), ...core.seed];
const findAppeal = (id) => core.seed.find((a) => a.id === id) || S.mine.find((a) => a.id === id);

function card(a) {
  const r = raised(a), t = total(a);
  return `<article class="card"><a class="cover" href="#/appeal/${esc(a.id)}"><img src="${esc(a.photo || "")}" alt="Photo of ${esc(a.Name || "this pet")}" loading="lazy" onerror="this.removeAttribute('src')"></a>
  <div class="body"><div class="row"><b class="name">${esc(a.Name || "Unnamed")}</b>${tagOf(a)}${a.mine ? '<span class="tag yours">Yours</span>' : ""}</div>
  <div class="small muted">${SPECIES[a.Type]}, ${a.Age} months · ${esc(core.state.get(a.State) || "")}</div>
  <div class="chips">${a.items.map((i) => `<span>${esc(i.label)}</span>`).join("")}</div>
  <div class="foot"><div class="bar" title="${rm(r)} of ${rm(t)}"><span style="width:${t ? Math.min(100, (100 * r) / t) : 0}%"></span></div>
  <div class="small muted">${rm(r)} of ${rm(t)} raised</div>
  <a class="btn" href="#/appeal/${esc(a.id)}">${r >= t ? "View" : "Give"}</a></div></div></article>`;
}

const F = { q: "", type: "", state: "", status: "", badge: false }; // list filters, kept while the visitor browses
const needsFunds = (a) => raised(a) < total(a);
function filtered() {
  const q = F.q.trim().toLowerCase();
  const list = allAppeals().filter((a) => a.items.length && (!q || (a.Name || "").toLowerCase().includes(q)) && (!F.type || String(a.Type) === F.type)
    && (!F.state || String(a.State) === F.state) && (!F.badge || a.badge || PICKS.has(a.id)) && (!F.status || (F.status === "open") === needsFunds(a)));
  const hot = (a) => (a.badge || PICKS.has(a.id)) && needsFunds(a);
  return [...list.filter(hot), ...list.filter((a) => !hot(a))];
}
const gridHtml = () => { const l = filtered(); return l.length ? l.map(card).join("") : '<p class="muted empty">No appeal matches these filters. Try a different name or clear the filters.</p>'; };
const countText = () => `${filtered().length} of ${allAppeals().filter((a) => a.items.length).length} appeals`;

function viewAppeals() {
  const all = allAppeals().filter((a) => a.items.length);
  const held = S.mine.filter((m) => m.status === "held");
  const states = [...new Set(all.map((a) => a.State))].map((id) => [id, core.state.get(id) || String(id)]).sort((x, y) => x[1].localeCompare(y[1]));
  const sel = (id, label, opts, v) => `<label class="f"><span class="sr">${label}</span><select id="${id}" aria-label="${label}">${opts.map(([val, t]) => `<option value="${val}" ${String(v) === String(val) ? "selected" : ""}>${esc(t)}</option>`).join("")}</select></label>`;
  return `<section class="hero">
    <h1>Fund the vet care a rescued pet is waiting for</h1>
    <p>Pick an appeal and give to one specific item: a vaccine, a neuter, a vet check. Each price comes from published SPCA and clinic rates, and the money is paid to the clinic against its invoice. ${SPONSOR} doubles gifts for the pets the waiting-time model expects to wait longest.</p>
    <div class="stats"><div><b>${all.length}</b>open appeals</div><div><b>${rm(all.reduce((t, a) => t + raised(a), 0))}</b>raised so far</div><div><b>${rm(S.pool)}</b>of ${rm(POOL0)} sponsor match left</div></div>
    <div class="cta"><a class="btn" href="#/new">I am a rescuer: start an appeal</a><a class="btn ghost" href="#/sponsor">For businesses: Sponsor Pro</a><a class="btn ghost" href="#/about">How it works</a></div>
  </section>
  ${held.length ? `<p class="notice">${held.length} of your appeals ${held.length > 1 ? "are" : "is"} held for review. <a href="#/new">See your appeals</a>.</p>` : ""}
  <div class="toolbar">
    <div class="search"><input id="q" type="search" placeholder="Search by pet name" aria-label="Search by pet name" value="${esc(F.q)}" autocomplete="off"></div>
    <div class="filters">
      ${sel("f-type", "Species", [["", "All species"], ["1", "Dogs"], ["2", "Cats"]], F.type)}
      ${sel("f-state", "State", [["", "All states"], ...states], F.state)}
      ${sel("f-status", "Funding status", [["", "Any status"], ["open", "Still needs funds"], ["done", "Fully funded"]], F.status)}
      <label class="check"><input type="checkbox" id="f-badge" ${F.badge ? "checked" : ""}> <span class="tag badge">Gifts doubled</span> only</label>
      <span class="count small muted" id="count" aria-live="polite">${countText()}</span>
      <button class="ghost small" id="f-clear" type="button">Clear</button>
    </div>
  </div>
  <div class="grid" id="grid">${gridHtml()}</div>`;
}

function bindAppeals() {
  const upd = () => { $("#grid").innerHTML = gridHtml(); $("#count").textContent = countText(); };
  $("#q").oninput = (e) => { F.q = e.target.value; upd(); };
  [["type", "f-type"], ["state", "f-state"], ["status", "f-status"]].forEach(([k, id]) => ($("#" + id).onchange = (e) => { F[k] = e.target.value; upd(); }));
  $("#f-badge").onchange = (e) => { F.badge = e.target.checked; upd(); };
  $("#f-clear").onclick = () => { Object.assign(F, { q: "", type: "", state: "", status: "", badge: false }); $("#view").innerHTML = viewAppeals(); bindAppeals(); };
}

function viewAppeal(id) {
  const a = findAppeal(id);
  if (!a) return `<p class="error">This appeal does not exist (it may have been reset). <a href="#/appeals">Back to appeals</a></p>`;
  const st = a.status === "held" ? `<p class="notice">Held for review: not visible to donors until a person approves it.</p>` : "";
  const items = a.items.map((it) => {
    const f = Math.min(funded(a, it), it.price), done = f >= it.price - 1e-9;
    return `<li><div><b>${esc(it.label)}</b> <span class="muted small">${rm(it.price)} (cap ${rm(it.cap)})</span><div class="small muted">${done ? "Funded and paid to the clinic (simulated)" : `${rm(it.price - f)} to go`}</div></div>
      ${done ? '<span class="tag done">Funded</span>' : `<button data-give="${esc(it.key)}" ${a.status === "held" ? "disabled" : ""}>Give</button>`}</li>`;
  }).join("");
  const rank = core.policy.badge;
  return `<p><a href="#/appeals">← All appeals</a></p><div class="split"><div><img class="photo" src="${esc(a.photo || "")}" alt="Photo of ${esc(a.Name || "this pet")}" onerror="this.removeAttribute('src')"></div>
  <div><h1>${esc(a.Name || "Unnamed")} ${tagOf(a)}</h1>
  <div class="muted">${SPECIES[a.Type]} · ${SEX[a.Gender]} · ${a.Age} months · ${esc(core.breed.get(a.Breed1) || "")} · ${esc(core.state.get(a.State) || "")} · Listed by ${esc(a.rescuer || "you")}</div>
  ${st}<h2>What ${esc(a.Name || "this pet")} needs</h2><ul class="items">${items || "<li>Nothing to fund.</li>"}</ul>
  <p class="small muted">${PICKS.has(a.id) ? `Gifts are doubled by ${esc(S.pro.name)}, a Sponsor Pro that funds ${segName(S.pro)}: the waiting-time model gives ${esc(a.Name || "this pet")} a ${pc(a.p)} chance of still waiting after 100 days, in the top ${pc(rank.share_of_appeals)} of that segment's open appeals with a photo.` : a.badge ? `Gifts are doubled because the waiting-time model gives ${esc(a.Name || "this pet")} a ${pc(a.p)} chance of still waiting after 100 days, in the top ${pc(rank.share_of_appeals)} of open appeals with a photo, where the sponsor's money goes first.` : `Waiting-time estimate: ${pc(a.p)} chance of still waiting after 100 days. The sponsor's match goes to the top ${pc(rank.share_of_appeals)} of open appeals with a photo, at most ${rank.cap_per_rescuer} per rescuer.`}</p>
  <h2>About</h2><p style="white-space:pre-line">${esc(a.Description || "No description.")}</p>
  ${a.mine ? "" : `<h2>Test the copy check</h2><p class="small muted">Re-post this pet as a different rescuer would: the photo is cropped, mirrored and brightened, the name changed. The check should hold it.</p><button class="ghost" id="copy">Try to re-post this pet</button>`}
  </div></div>`;
}

function bindAppeal(id) {
  const a = findAppeal(id);
  if (!a) return;
  document.querySelectorAll("[data-give]").forEach((b) => (b.onclick = () => openCheckout(a, a.items.find((i) => i.key === b.dataset.give))));
  const c = $("#copy");
  if (c) c.onclick = async () => {
    c.disabled = true; c.textContent = "Preparing the copy…";
    const file = await makeCopy(a);
    const other = a.Name === "Lucky" ? "Coco" : "Lucky";
    const words = a.Name.split(/\s+/).filter((w) => w.length >= 3).map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    const desc = words.length ? (a.Description || "").replace(new RegExp(`\\b(${words.join("|")})\\b`, "gi"), other) : a.Description;
    prefill = { fields: { ...a, Name: other, Description: desc }, file };
    location.hash = "#/new";
  };
}

async function makeCopy(a) {
  const bmp = await createImageBitmap(await (await fetch(a.photo)).blob());
  const s = Math.sqrt(0.8 + Math.random() * 0.1), cw = Math.round(bmp.width * s), ch = Math.round(bmp.height * s);
  const x = Math.floor(Math.random() * (bmp.width - cw + 1)), y = Math.floor(Math.random() * (bmp.height - ch + 1));
  const c = document.createElement("canvas");
  c.width = cw; c.height = ch;
  const ctx = c.getContext("2d");
  ctx.translate(cw, 0); ctx.scale(-1, 1); ctx.filter = "brightness(1.12)";
  ctx.drawImage(bmp, x, y, cw, ch, 0, 0, cw, ch);
  const blob = await new Promise((r) => c.toBlob(r, "image/jpeg", 0.8));
  return new File([blob], "repost.jpg", { type: "image/jpeg" });
}

function openCheckout(a, it) {
  const d = $("#checkout"), R = it.price - funded(a, it), mf = matchFor(a), m = !!mf;
  const suggest = Math.max(core.policy.fees.min_gift, Math.ceil((R + core.policy.fees.card_fixed) / ((1 - core.policy.fees.card_pct) + (m ? 1 : 0))));
  d.innerHTML = `<form method="dialog" class="in"><div class="sim">TEST GIFT · NO CARD, NO MONEY MOVES</div>
    <h2 style="margin:0">${esc(it.label)} for ${esc(a.Name || "this pet")}</h2>
    <div class="small muted">${rm(R)} still needed${m ? `; ${esc(mf.by)} doubles your gift (pool ${rm(mf.left)} left)` : ""}.</div>
    <label>Your gift (RM) <input name="gift" type="number" min="${core.policy.fees.min_gift}" max="5000" step="1" value="${suggest}" required></label>
    <label>Optional tip to PetFinder.my <select name="tip"><option value="0" selected>0%</option><option value="5">5%</option><option value="10">10%</option></select></label>
    <label style="flex-direction:row;align-items:center;font-weight:400"><input type="checkbox" name="monthly"> Repeat monthly (records a simulated pledge)</label>
    <table class="sum" id="sum"></table>
    <div id="ts"></div><p class="small" id="msg" style="color:var(--bad)" role="alert"></p>
    <div class="row"><button value="pay" id="pay">Record a test gift</button><button value="cancel" class="ghost" formnovalidate>Cancel</button></div></form>`;
  const f = $("form", d), sum = $("#sum", d);
  const upd = () => {
    const g = Math.max(0, Number(f.gift.value) || 0), q = quote(a, g, Number(f.tip.value));
    const ok = g >= core.policy.fees.min_gift && g <= 5000;
    $("#pay", d).disabled = !ok;
    sum.innerHTML = `<tr><td>Charged to you</td><td class="num">${rm(q.charged)}</td></tr><tr><td>Card fee (3% + RM1)</td><td class="num">−${rm(q.fee)}</td></tr>
      ${q.tip ? `<tr><td>Tip to PetFinder.my</td><td class="num">−${rm(q.tip)}</td></tr>` : ""}${q.match ? `<tr><td>Sponsor match</td><td class="num">+${rm(q.match)}</td></tr>` : ""}
      <tr><td><b>Goes to ${esc(a.Name || "this pet")}'s vet care</b></td><td class="num"><b>${rm(Math.max(0, q.toCare))}</b></td></tr>
      ${ok ? "" : `<tr><td colspan="2" class="small" style="color:var(--bad)">Gifts are between ${rm(core.policy.fees.min_gift)} and RM5,000.</td></tr>`}`;
  };
  f.oninput = upd; upd();
  let server = null;
  f.onsubmit = async (e) => {
    if (e.submitter?.value !== "pay") return; // Cancel closes the dialog as before
    e.preventDefault();
    const msg = $("#msg", d), pay = $("#pay", d), g = Number(f.gift.value);
    pay.disabled = true; msg.style.color = ""; msg.textContent = "Checking with the server…";
    server = await guard("gift", $("#ts", d), { pet: a.id, item: it.key, gift: g, match: quote(a, g, 0).match });
    if (!server.ok) { msg.style.color = "var(--bad)"; msg.textContent = server.why; upd(); return; }
    d.close("pay");
  };
  d.onclose = () => {
    if (d.returnValue !== "pay") return;
    const q = quote(a, Number(f.gift.value), Number(f.tip.value), server?.match), mf = matchFor(a);
    if (server?.match_denied) log({ kind: "match", pet: a.id, name: a.Name, item: it.label, amount: 0, note: `${mf?.by || SPONSOR}: this connection's daily match allowance is used up` });
    log({ kind: "gift", pet: a.id, name: a.Name, item: it.label, amount: q.gift, note: "Your gift (test)" });
    log({ kind: "fee", pet: a.id, name: a.Name, amount: -q.fee, note: "Card fee 3% + RM1 (Stripe Malaysia list price)" });
    if (q.tip) log({ kind: "tip", pet: a.id, name: a.Name, amount: q.tip, note: "Optional tip to PetFinder.my" });
    if (q.match && mf) {
      if (mf.pro) S.pro.pool -= q.match; else S.pool -= q.match;
      log({ kind: "match", pet: a.id, name: a.Name, item: it.label, amount: q.match, note: `${mf.by}: gift doubled`, ...(mf.pro ? { pro: true } : {}) });
    }
    if (f.monthly.checked) log({ kind: "pledge", pet: a.id, name: a.Name, amount: 0, note: `Monthly pledge of ${rm(q.gift)} recorded (simulated)` });
    allocate(a, it.key, q.toCare);
    save(); route();
  };
  d.showModal();
}

function viewLedger() {
  const sum = (k) => S.ledger.filter((e) => e.kind === k).reduce((s, e) => s + e.amount, 0);
  const gifts = sum("gift"), fees = -sum("fee"), tips = sum("tip") + sum("premium"), match = sum("match"), paid = -sum("payout");
  const held = gifts - fees + match - paid;
  const rows = [...S.ledger].reverse().slice(0, 300).map((e) => `<tr><td class="small muted">${new Date(e.t).toLocaleString("en-MY", { dateStyle: "medium", timeStyle: "short" })}</td><td>${esc(cap(e.kind))}</td>
    <td>${esc(e.name || "")}${e.item ? ` · ${esc(e.item)}` : ""}</td><td class="num">${e.amount ? rm(e.amount) : ""}</td><td class="small">${esc(e.note || "")}</td></tr>`).join("");
  return `<h1>Ledger</h1><p class="muted">Every gift, fee, match and clinic payout in this browser's sandbox. PetFinder.my holds donor money and pays clinics against invoices; rescuers never handle cash. All entries are simulated.</p>
  <div class="kpis"><div class="kpi">Donor gifts<b>${rm(gifts)}</b></div><div class="kpi">Card fees<b>${rm(fees)}</b></div><div class="kpi">Sponsor match used<b>${rm(match)}</b></div>
  <div class="kpi">Paid to clinics<b>${rm(paid)}</b></div><div class="kpi">Held for pet care<b>${rm(held)}</b></div><div class="kpi">To PetFinder.my (tips, Sponsor Pro fees)<b>${rm(tips)}</b></div></div>
  <table><thead><tr><th>When</th><th>Entry</th><th>Pet · item</th><th class="num">Amount</th><th>Note</th></tr></thead><tbody>${rows || '<tr><td colspan="5">No entries yet.</td></tr>'}</tbody></table>
  <p><button class="ghost" id="reset">Reset the demo data in this browser</button></p>`;
}

// ---------- rescuer flow ----------
const opt = (o, sel) => Object.entries(o).map(([v, t]) => `<option value="${v}" ${String(sel) === v ? "selected" : ""}>${esc(t)}</option>`).join("");
function breedOptions(type, sel) {
  return core.labels.breeds.filter(([, t]) => t === type).sort((x, y) => x[2].localeCompare(y[2]))
    .map(([id, , n]) => `<option value="${id}" ${id === sel ? "selected" : ""}>${esc(n)}</option>`).join("");
}

function viewNew() {
  const p = prefill?.fields || {}, type = p.Type || 2;
  const colors = Object.fromEntries(core.labels.colors), states = Object.fromEntries(core.labels.states.map(([id, n]) => [id, n]));
  const mine = S.mine.map((m) => `<tr><td>${esc(m.Name || "Unnamed")}</td><td>${m.status === "held" ? '<span class="tag held">Held for review</span>' : m.status === "open" ? '<span class="tag done">Open</span>' : esc(m.status)}</td>
    <td class="small">${esc((m.reasons || []).join("; "))}</td><td>${m.status === "held" ? `<button class="ghost" data-rel="${m.id}">Reviewer: release</button> <button class="ghost" data-rej="${m.id}">Reviewer: reject</button>` : m.status === "open" ? `<a href="#/appeal/${m.id}">View</a>` : ""}</td></tr>`).join("");
  return `<h1>New appeal</h1><p class="muted">Fill in a listing as a rescuer would. On submit, this browser checks the photo and text against 18,510 starter listings, prices the vet items from the health fields, and estimates the waiting time. Nothing leaves your device.</p>
  ${prefill ? `<p class="notice">Pre-filled with a re-posted copy of ${esc(prefill.fields.Name ? "a listed pet" : "a pet")}: cropped, mirrored and brightened photo, name changed. Press "Check and publish".</p>` : ""}
  <form class="appeal panel" id="fm" novalidate>
    <label><span class="lab">Pet name <span class="hint">Optional</span></span><input name="Name" maxlength="40" value="${esc(p.Name || "")}"></label>
    <label>Species<select name="Type">${opt(SPECIES, type)}</select></label>
    <label>Age in months<input name="Age" type="number" min="0" max="255" step="1" value="${p.Age ?? 3}" required></label>
    <label>Sex<select name="Gender">${opt(SEX, p.Gender || 1)}</select></label>
    <label>Breed<select name="Breed1">${breedOptions(type, p.Breed1 || (type === 1 ? 307 : 266))}</select></label>
    <label>Main colour<select name="Color1">${opt(colors, p.Color1 || 1)}</select></label>
    <label>Second colour<select name="Color2">${opt({ 0: "None", ...colors }, p.Color2 || 0)}</select></label>
    <label>Size when grown<select name="MaturitySize">${opt({ 1: "Small", 2: "Medium", 3: "Large", 4: "Extra large" }, p.MaturitySize || 2)}</select></label>
    <label>Fur length<select name="FurLength">${opt({ 1: "Short", 2: "Medium", 3: "Long" }, p.FurLength || 1)}</select></label>
    <label>Vaccinated<select name="Vaccinated">${opt(YN, p.Vaccinated || 2)}</select></label>
    <label>Dewormed<select name="Dewormed">${opt(YN, p.Dewormed || 2)}</select></label>
    <label>Spayed / neutered<select name="Sterilized">${opt(YN, p.Sterilized || 2)}</select></label>
    <label>Health<select name="Health">${opt(HEALTH, p.Health || 1)}</select></label>
    <label>Number of pets in listing<input name="Quantity" type="number" min="1" max="20" step="1" value="${p.Quantity || 1}" required></label>
    <label>Adoption fee (RM)<input name="Fee" type="number" min="0" max="3000" step="1" value="${p.Fee ?? 0}" required></label>
    <label>State<select name="State">${opt(states, p.State || 41326)}</select></label>
    <label class="wide"><span class="lab">Photos <span class="hint">The first photo is checked and scored. JPEG or PNG</span></span><input name="photos" type="file" accept="image/*" multiple></label>
    ${prefill?.file ? `<div class="wide small muted">Attached: re-posted photo (${Math.round(prefill.file.size / 1024)} KB)</div>` : ""}
    <label class="wide"><span class="lab">Description <span class="hint">Any language, up to 4,000 characters</span></span><textarea name="Description" maxlength="4000">${esc(p.Description || "")}</textarea></label>
    <div class="wide" id="ts"></div>
    <div class="wide row"><button id="go">Check and publish</button><span class="progress" id="status"></span></div>
  </form><div id="result"></div>
  ${S.mine.length ? `<h2>Your appeals</h2><table><thead><tr><th>Pet</th><th>Status</th><th>Why</th><th></th></tr></thead><tbody>${mine}</tbody></table>` : ""}`;
}

function readForm(fm) {
  const n = (k, lo, hi) => { const v = Number(fm.elements[k].value); if (!Number.isFinite(v) || v < lo || v > hi) throw new Error(`${fm.elements[k].closest("label").firstChild.textContent.trim()} must be between ${lo} and ${hi}.`); return Math.round(v); };
  return { Name: fm.Name.value.trim(), Type: n("Type", 1, 2), Age: n("Age", 0, 255), Gender: n("Gender", 1, 3), Breed1: n("Breed1", 0, 307), Breed2: 0,
    Color1: n("Color1", 1, 7), Color2: n("Color2", 0, 7), Color3: 0, MaturitySize: n("MaturitySize", 1, 4), FurLength: n("FurLength", 1, 3),
    Vaccinated: n("Vaccinated", 1, 3), Dewormed: n("Dewormed", 1, 3), Sterilized: n("Sterilized", 1, 3), Health: n("Health", 1, 3),
    Quantity: n("Quantity", 1, 20), Fee: n("Fee", 0, 3000), State: n("State", 41324, 41415), VideoAmt: 0, Description: fm.Description.value.slice(0, 4000) };
}

async function decode(blob) {
  const bmp = await createImageBitmap(blob, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  // Starter photos are decoded at full size, as Pillow does; very large uploads are first reduced to 2,048 px.
  const s = Math.min(1, 2048 / Math.max(bmp.width, bmp.height)), w = Math.max(1, Math.round(bmp.width * s)), h = Math.max(1, Math.round(bmp.height * s));
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0, w, h);
  return { rgb: ml.rgbaToRgb(ctx.getImageData(0, 0, w, h).data), w, h, thumb: thumbOf(c) };
}
function thumbOf(c) {
  const s = Math.min(1, 480 / Math.max(c.width, c.height)), t = document.createElement("canvas");
  t.width = Math.round(c.width * s); t.height = Math.round(c.height * s);
  t.getContext("2d").drawImage(c, 0, 0, t.width, t.height);
  return t.toDataURL("image/jpeg", 0.8);
}

async function embed(img) {
  const x = ml.dinoInput(img.rgb, img.w, img.h);
  const out = await dup.sess.run({ pixel_values: new ort.Tensor("float32", x, [1, 3, 224, 224]) });
  return ml.l2norm(out.pooler_output.data);
}

function photoCheck(emb, ph) {
  const { g8, gscale, gph, gpet } = dup, n = gpet.length;
  let bc = -2, bci = -1, bd = 65, bdi = -1;
  for (let i = 0; i < n; i++) {
    let s = 0;
    const o = i * 384;
    for (let j = 0; j < 384; j++) s += g8[o + j] * emb[j];
    s *= gscale[i];
    if (s > bc) { bc = s; bci = i; }
    const d = ml.hamming(ph, gph[i]);
    if (d < bd) { bd = d; bdi = i; }
  }
  const own = S.mine.filter((m) => m.emb && m.status !== "rejected").map((m) => ({ m, c: m.emb.reduce((s, v, j) => s + v * emb[j], 0), d: ml.hamming(ph, m.ph) }));
  const P = core.policy.dup, pa = ml.pctOf(P.phash_null_sorted, -bd), pb = ml.pctOf(P.dino_null_sorted, bc);
  const res = { cos: bc, d: bd, score: Math.max(pa, pb), match: gpet[pb >= pa ? bci : bdi], viaPhash: pa >= P.combo_thr, viaDino: pb >= P.combo_thr };
  res.held = res.score >= P.combo_thr;
  for (const x of own) { // one open appeal per pet: the rescuer's own earlier appeals are checked the same way
    const qa = ml.pctOf(P.phash_null_sorted, -x.d), qb = ml.pctOf(P.dino_null_sorted, x.c);
    if (Math.max(qa, qb) >= P.combo_thr) return { held: true, ownMatch: x.m, cos: x.c, d: x.d, score: Math.max(qa, qb), viaPhash: qa >= P.combo_thr, viaDino: qb >= P.combo_thr };
  }
  return res;
}

function textCheck(text) {
  const words = ml.wordCount(text), P = core.policy.dup;
  if (words < P.text_min_words) return { skipped: true, words };
  const norm = ml.normText(text), q = ml.tfidfDense(norm, dup.voc), c = ml.cosineIndexed(q, dup.tix, dup.voc, dup.tnorm);
  let bi = 0;
  for (let i = 1; i < c.length; i++) if (c[i] > c[bi]) bi = i;
  const own = S.mine.find((m) => m.textNorm && m.status !== "rejected" && ml.cosineTexts(norm, m.textNorm, dup.voc) >= P.text_thr);
  return { words, cos: c[bi], match: dup.tpet[bi], held: c[bi] >= P.text_thr || !!own, ownMatch: own, norm };
}

async function submit(fm) {
  const st = $("#status"), out = $("#result"), btn = $("#go");
  out.innerHTML = "";
  let f;
  try { f = readForm(fm); } catch (e) { out.innerHTML = `<p class="error">${esc(e.message)}</p>`; return; }
  const files = [...fm.photos.files];
  const file = files[0] || prefill?.file || null;
  f.PhotoAmt = files.length || (prefill?.file ? 1 : 0);
  btn.disabled = true;
  const checks = [];
  try {
    await ensureDup(st);
    let img = null, emb = null, ph = null;
    if (file) {
      st.textContent = "Reading the photo…"; await tick();
      try { img = await decode(file); } catch { checks.push({ cls: "info", h: "Photo: Could not be read", b: "The file is not an image this browser can open. The appeal is checked without a photo; add a JPEG or PNG to include it." }); f.PhotoAmt = 0; }
    }
    if (img) {
      st.textContent = "Running the photo model on this device…"; await tick();
      emb = await embed(img); ph = ml.hexToU32(ml.phash(img.rgb, img.w, img.h)); // [hi, lo] words, the form hamming() takes
      const r = photoCheck(emb, ph), P = core.policy.dup;
      const seen = (x) => core.seed.find((a) => a.id === x);
      const other = r.ownMatch ? { photo: r.ownMatch.photo, name: `your appeal "${r.ownMatch.Name || "Unnamed"}"` } : seen(r.match) ? { photo: seen(r.match).photo, name: `${seen(r.match).Name}, listed by ${seen(r.match).rescuer}` } : { photo: "", name: `starter listing ${r.match}` };
      checks.push({ cls: r.held ? "held" : "ok", h: r.held ? (r.ownMatch ? "Photo: You already have an appeal for this pet" : "Photo: Matches another rescuer's pet, held for review") : "Photo: No copy found",
        b: `Closest listing: ${esc(other.name)}. Photo-model similarity ${r.cos.toFixed(3)}, fingerprint (pHash) distance ${r.d} of 64. Only ${(100 * (1 - r.score)).toFixed(1)}% of honest listings come this close to another rescuer's photo; the hold line is the closest 1%.${r.held && !r.viaPhash ? " The fingerprint alone would not have caught this one." : ""}`,
        cmp: r.held ? [img.thumb, other.photo] : null });
    } else if (!checks.length) checks.push({ cls: "info", h: "Photo: None attached", b: "Without a photo only the description is checked, the waiting-time model uses the form alone, and the appeal cannot get the sponsor's match." });
    st.textContent = "Comparing the description…"; await tick();
    const t = textCheck(f.Description);
    checks.push(t.skipped ? { cls: "info", h: "Description: Too short to compare", b: `${t.words} words; descriptions of 10 words or more are compared with other rescuers' listings.` }
      : { cls: t.held ? "held" : "ok", h: t.held ? "Description: Matches another listing, held for review" : "Description: No copy found", b: `Closest text similarity ${t.cos.toFixed(3)} (hold line ${core.policy.dup.text_thr.toFixed(3)}, set so 1% of honest descriptions are held).` });
    const flags = ml.contactFlags(f.Description);
    checks.push(flags.length ? { cls: "held", h: "Contact details: Found in the text, held for review", b: `Found: ${flags.map(cap).join(", ")}. Donations must go through the platform, so links, bank details and phone numbers are checked by a person. This is a plain rule, not a model.` }
      : { cls: "ok", h: "Contact details: None in the text", b: "Plain rule that looks for links, bank names and phone numbers." });
    const items = ml.appealItems(f), p = ml.scoreLongStay(core.spec, f, emb), B = core.policy.badge;
    const myBadges = S.mine.filter((m) => m.badge && m.status === "open").length;
    const held = checks.some((c) => c.cls === "held");
    const photoOk = !!emb || !B.photo_required; // the match needs a photo the copy check could run on
    const badge = items.length > 0 && photoOk && p >= B.threshold && myBadges < B.cap_per_rescuer;
    checks.push(items.length ? { cls: "ok", h: `Appeal: ${items.length} item${items.length > 1 ? "s" : ""}, ${rm(items.reduce((s, i) => s + i.price, 0))}`, b: items.map((i) => `${esc(i.label)} ${rm(i.price)} (cap ${rm(i.cap)})`).join(" · ") + (f.Quantity > 1 ? ` · priced for ${f.Quantity} pets` : "") }
      : { cls: "info", h: "Appeal: Nothing to fund", b: "The listing records the pet as vaccinated, dewormed, spayed or neutered (or under 4 months) and healthy. There is no vet item to raise money for." });
    checks.push({ cls: "info", h: `Waiting-time estimate: ${pc(p)} chance of still waiting after 100 days`, b: `${badge ? `In the top ${pc(B.share_of_appeals)} of open appeals with a photo: gifts are doubled by the sponsor.` : p >= B.threshold && items.length && !photoOk ? "High enough for the match, but the match needs a photo: only appeals with a photo can be checked for copies." : p >= B.threshold && items.length ? `High enough for the match, but you already have ${B.cap_per_rescuer} matched appeals.` : `The match goes to appeals above ${pc(B.threshold)}.`} The model ranks a pet who waited above one adopted sooner 77% of the time on rescuers it never saw; it is weakest for pets aged 4 to 12 months and for listings without a photo.` });
    const gate = items.length ? await guard("appeal", $("#ts"), { held }) : { ok: true };
    if (!gate.ok) checks.push({ cls: "held", h: "Appeal: Not submitted", b: esc(gate.why) });
    else if (items.length) {
      const id = "U-" + Math.random().toString(36).slice(2, 8);
      const textNorm = ml.normText(f.Description);
      S.mine.unshift({ ...f, id, mine: true, items, p, badge: badge && !held, photo: img?.thumb || "", status: held ? "held" : "open",
        reasons: checks.filter((c) => c.cls === "held").map((c) => c.h), emb: emb ? Array.from(emb, (v) => Math.round(v * 1e4) / 1e4) : null, ph, textNorm, rescuer: "you" });
      save();
      checks.push({ cls: held ? "held" : "ok", h: held ? "Held: A person reviews it before donors see it" : "Published", b: held ? "A held appeal can be a legitimate hand-over between rescuers, so a person decides. Use the reviewer buttons under Your appeals to play that role." : `<a href="#/appeal/${id}">Open the appeal</a>` });
    }
    out.innerHTML = `<h2>Checks</h2><ul class="checks">${checks.map((c) => `<li class="${c.cls}"><b>${c.h}</b><div class="small">${c.b}</div>${c.cmp ? `<div class="compare"><figure style="margin:0"><img src="${c.cmp[0]}" alt="Uploaded photo"><figcaption class="small muted">Uploaded</figcaption></figure><figure style="margin:0">${c.cmp[1] ? `<img src="${esc(c.cmp[1])}" alt="Matched listing">` : '<div class="muted small">Starter photo not bundled in the demo</div>'}<figcaption class="small muted">Existing listing</figcaption></figure></div>` : ""}</li>`).join("")}</ul>`;
    prefill = null;
  } catch (e) {
    console.error(e);
    out.innerHTML = `<p class="error">Something went wrong while checking: ${esc(e.message)}. Reload the page and try again.</p>`;
  } finally { btn.disabled = false; st.textContent = ""; }
}

function bindNew() {
  const fm = $("#fm");
  fm.Type.onchange = () => { fm.Breed1.innerHTML = breedOptions(Number(fm.Type.value), Number(fm.Type.value) === 1 ? 307 : 266); };
  fm.onsubmit = (e) => { e.preventDefault(); submit(fm); };
  document.querySelectorAll("[data-rel]").forEach((b) => (b.onclick = () => { const m = S.mine.find((x) => x.id === b.dataset.rel); m.status = "open"; m.reasons.push("released by reviewer"); save(); route(); }));
  document.querySelectorAll("[data-rej]").forEach((b) => (b.onclick = () => { const m = S.mine.find((x) => x.id === b.dataset.rej); m.status = "rejected"; save(); route(); }));
  ensureDup($("#status")).catch((e) => { $("#status").textContent = `Could not load the models: ${e.message}`; });
}

function viewAbout() {
  const P = core.policy;
  return `<div class="prose"><h1>How it works</h1>
  <p>CareLedger turns a listing into a priced vet-care appeal. Items come from the listing's health fields and are priced from published SPCA Selangor and clinic prices, each with a cap, so nobody types in an amount. Donors pay for an item; PetFinder.my holds the money and pays the clinic against its invoice. Payments, the sponsor, invoices and payouts are simulated in this demo.</p>
  <h2>Two models, both running in this browser</h2>
  <p><b>Copy check.</b> A new appeal is held for a person if its photo or description is closer to another rescuer's listing than 99% of honest listings are. Photo: Meta's DINOv2-small (Apache-2.0), exported to ONNX with 8-bit weights (24 MB), combined with a pHash fingerprint. Description: letter-sequence (character n-gram) TF-IDF, which beat two neural text models when names and numbers change. On 2,000 photos with seven edits each, the combination catches 83% of copies in the notebook, against 38% for the fingerprint alone.</p>
  <p><b>Waiting-time model.</b> Logistic regression on the listing fields, a yes/no for having no photo, and 32 numbers summarising the photo. Graded on rescuers it never saw, it ranks a pet who waited over 100 days above one adopted sooner 77% of the time (AUC 0.77; the same model without the photo numbers 0.74). The sponsor's match goes to the top ${pc(P.badge.share_of_appeals)} of open appeals with a photo by this estimate, at most ${P.badge.cap_per_rescuer} per rescuer; a photo is required because only a photo can be checked for copies. In the notebook that reached pets who really waited 56% of the time, against 24% for random picks among the same appeals.</p>
  <p><b>Sponsor Pro.</b> A business can pay to aim its own match pool at one state and species. Inside each offered segment the model's picks reached pets who really waited ${pc(Math.min(...P.premium.segments.map((g) => g.model)))} to ${pc(Math.max(...P.premium.segments.map((g) => g.model)))} of the time in the notebook, against ${pc(Math.min(...P.premium.segments.map((g) => g.random)))} to ${pc(Math.max(...P.premium.segments.map((g) => g.random)))} for random picks among the same pets. Segments with fewer than ${P.premium.min_eligible} eligible pets are not offered. PetFinder.my keeps an assumed ${pc(P.premium.fee_pct)} fee. <a href="#/sponsor">See Sponsor Pro</a>.</p>
  <h2>Limits</h2><p>Copies neither method flags stay unknown. A new photo of the same pet from another angle is usually not caught. The waiting-time model learns correlations from one 2019 snapshot. In this demo the listing index sits in the browser; a live version should keep it on a server so nobody can probe the threshold.</p></div>`;
}

function viewSponsor() {
  const P = core.policy.premium, B = core.policy.badge;
  const row = (g) => `<tr><td>${esc(cap(segName(g)))}</td><td class="num">${g.eligible.toLocaleString("en-MY")}</td><td class="num"><b>${pc(g.model)}</b></td><td class="num">${pc(g.oldest)}</td><td class="num">${pc(g.random)}</td></tr>`;
  const below = P.segments.filter((g) => g.vs_national + 2 * g.se_national < 0);
  const evidence = `<table><thead><tr><th>Segment</th><th class="num">Eligible pets in the data</th><th class="num">Model</th><th class="num">Oldest first</th><th class="num">Random</th></tr></thead><tbody>${P.segments.map(row).join("")}</tbody></table>
    <p class="small muted">Share of match badges that reached pets still waiting after 100 days, on rescuers the model never saw (notebook Part 6, 25 test splits). The free national pool reaches ${pc(P.national_hit)}. ${below.map((g) => `For ${segName(g)} the model reaches fewer (${pc(g.model)}) because few of them wait long, so that pool reaches fewer long waiters than the national pool would.`).join(" ")} Other state and species pairs have fewer than ${P.min_eligible} eligible pets in the data and are not offered, so a sponsor cannot aim at one rescuer it knows.</p>`;
  if (!S.pro) return `<div class="prose"><h1>Sponsor Pro</h1>
    <p>A business that funds match money, such as a vet chain or a pet-food brand, can pay for two extras. Its own match pool goes to pets in one state and species it chooses, ranked by the waiting-time model, and it gets a report of where each ringgit went: which pet, which vet item, which clinic payment. The free sponsor pool stays national. PetFinder.my keeps a fee on the pool. Payment is simulated.</p>
    <h2>What the model adds in each segment</h2>${evidence}<h2>Start Sponsor Pro</h2></div>
    <form class="appeal" id="pro">
      <label>Company name <input name="name" maxlength="60" required placeholder="Your company (fictional)"></label>
      <label>Segment <select name="seg">${P.segments.map((g, i) => `<option value="${i}">${esc(cap(segName(g)))}</option>`).join("")}</select></label>
      <label>Match pool per month <select name="pool">${[500, 1000, 2000, 5000].map((x) => `<option value="${x}" ${x === 1000 ? "selected" : ""}>${rm(x)}</option>`).join("")}</select></label>
      <div class="wide" id="pro-sum"></div>
      <div class="wide"><button>Start Sponsor Pro (test, no card)</button></div>
    </form>`;
  const g = proSeg(), mine = S.ledger.filter((e) => e.pro), pets = new Set(mine.map((e) => e.pet));
  const used = mine.reduce((t, e) => t + e.amount, 0);
  const paid = -S.ledger.filter((e) => e.kind === "payout" && pets.has(e.pet) && e.t >= S.pro.t).reduce((t, e) => t + e.amount, 0);
  const held = S.mine.filter((m) => m.status === "held" && Number(m.Type) === S.pro.type && Number(m.State) === S.pro.state).length;
  const picks = allAppeals().filter((a) => PICKS.has(a.id));
  const rows = [...mine].reverse().map((e) => `<tr><td class="small muted">${new Date(e.t).toLocaleString("en-MY", { dateStyle: "medium", timeStyle: "short" })}</td><td>${esc(e.name || "")}${e.item ? ` · ${esc(e.item)}` : ""}</td><td class="num">${rm(e.amount)}</td></tr>`).join("");
  return `<h1>Sponsor Pro: ${esc(S.pro.name)}</h1>
  <p class="muted">Funds ${segName(g)} with ${rm(S.pro.pool0)} a month; PetFinder.my keeps ${rm(S.pro.fee)}. Started ${new Date(S.pro.t).toLocaleDateString("en-MY", { dateStyle: "medium" })}. Payment simulated.</p>
  <div class="kpis"><div class="kpi">Match pool left<b>${rm(S.pro.pool)}</b></div><div class="kpi">Gifts doubled<b>${rm(used)}</b></div><div class="kpi">Paid to clinics for these pets<b>${rm(paid)}</b></div>
  <div class="kpi">Fee to PetFinder.my<b>${rm(S.pro.fee)}</b></div><div class="kpi">Pets doubled now<b>${PICKS.size}</b></div><div class="kpi">Appeals here held as possible copies<b>${held}</b></div></div>
  <h2>Pets your pool doubles now</h2>
  <p class="small muted">The waiting-time model ranks the open appeals with a photo among ${segName(g)}; the top ${pc(B.share_of_appeals)}, at least one and at most ${B.cap_per_rescuer} per rescuer, are doubled from your pool first. This demo has only a few appeals per segment. In the notebook this segment has ${g.eligible.toLocaleString("en-MY")} eligible pets, and the model's picks reached pets who really waited ${pc(g.model)} of the time, against ${pc(g.random)} for random picks among them.</p>
  <div class="grid">${picks.map(card).join("") || '<p class="muted empty">No open appeal with a photo in this segment right now; the pool waits.</p>'}</div>
  <h2>Report: gifts your pool doubled</h2>
  <table><thead><tr><th>When</th><th>Pet · item</th><th class="num">Doubled</th></tr></thead><tbody>${rows || '<tr><td colspan="3">None yet. Give to one of the pets above to see it here.</td></tr>'}</tbody></table>
  <p><button class="ghost" id="pro-end">End Sponsor Pro</button></p>`;
}

function bindSponsor() {
  const f = $("#pro"), P = core.policy.premium;
  if (f) {
    const upd = () => { const pool = Number(f.pool.value), fee = Math.round(pool * P.fee_pct); $("#pro-sum").innerHTML = `<p class="small">Charged each month: <b>${rm(pool + fee)}</b>. ${rm(pool)} doubles gifts to pets; ${rm(fee)} (${pc(P.fee_pct)}, an assumed fee) goes to PetFinder.my.</p>`; };
    f.oninput = upd; upd();
    f.onsubmit = (e) => {
      e.preventDefault();
      const g = P.segments[Number(f.seg.value)], pool = Number(f.pool.value), fee = Math.round(pool * P.fee_pct);
      const name = f.name.value.trim().slice(0, 60) || "Your company (fictional)";
      S.pro = { name, type: g.type, state: g.state, pool0: pool, pool, fee, t: Date.now() };
      log({ kind: "premium", name, amount: fee, note: `Sponsor Pro for ${segName(g)}: ${rm(pool)} match pool, ${rm(fee)} fee to PetFinder.my (simulated)` });
      save(); route();
    };
  }
  const end = $("#pro-end");
  if (end) end.onclick = () => {
    if (!confirm("End Sponsor Pro? The unused pool is returned (simulated).")) return;
    log({ kind: "premium", name: S.pro.name, amount: 0, note: `Sponsor Pro ended; ${rm(S.pro.pool)} unused pool returned (simulated)` });
    S.pro = null; save(); route();
  };
}

// ---------- router ----------
async function route() {
  const [, page, id] = (location.hash || "#/appeals").split("/");
  document.querySelectorAll("[data-nav]").forEach((a) => a.classList.toggle("active", a.dataset.nav === page || (page === "appeal" && a.dataset.nav === "appeals")));
  const v = $("#view");
  try {
    if (!core) await loadCore();
    PICKS = proPicks();
    if (page === "appeal") { v.innerHTML = viewAppeal(decodeURIComponent(id || "")); bindAppeal(decodeURIComponent(id || "")); }
    else if (page === "new") { v.innerHTML = viewNew(); bindNew(); }
    else if (page === "ledger") { v.innerHTML = viewLedger(); $("#reset").onclick = () => { if (confirm("Reset all demo gifts and appeals in this browser?")) { S = freshState(); seedEarlierGifts(); S.seeded = true; save(); route(); } }; }
    else if (page === "about") v.innerHTML = viewAbout();
    else if (page === "sponsor") { v.innerHTML = viewSponsor(); bindSponsor(); }
    else { v.innerHTML = viewAppeals(); bindAppeals(); }
  } catch (e) {
    console.error(e);
    v.innerHTML = `<p class="error">The demo could not load its data: ${esc(e.message)}.</p>`;
  }
  if (page !== "new") window.scrollTo(0, 0);
}
addEventListener("hashchange", route);
route();
