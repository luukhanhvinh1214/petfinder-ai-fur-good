// Write gate for the demo: Turnstile + rate limits + caps, in front of a D1 ledger. Static files never reach this code.
const MIN_GIFT = 5, MAX_GIFT = 5000;        // RM; same bounds as the checkout form
const MATCH_PER_GIFT = 100;                 // RM the sponsor adds to one gift, at most
const MATCH_PER_IP_DAY = 300;               // RM of sponsor money one IP can draw in 24 h
const MIN = 60e3, DAY = 864e5;
const PER_MIN = { gift: 10, appeal: 6 };    // requests per IP per minute; same numbers per actor
const APPEALS_PER_IP_DAY = 20, GIFTS_PER_IP_DAY = 50;
const VERIFY = "https://challenges.cloudflare.com/turnstile/v0/siteverify";

const json = (o, status = 200, h = {}) => new Response(JSON.stringify(o), { status, headers: { "content-type": "application/json", "cache-control": "no-store", ...h } });

// Add `add` to counter `k` for the current window unless that would pass `cap`. Atomic: one statement, no read-then-write.
async function take(db, k, span, add, cap) {
  const win = Math.floor(Date.now() / span);
  const r = await db.prepare(
    "INSERT INTO counter(k,win,n) VALUES(?1,?2,?3) ON CONFLICT(k) DO UPDATE SET n = CASE WHEN win=?2 THEN n+?3 ELSE ?3 END, win=?2 WHERE win<>?2 OR n+?3<=?4 RETURNING n"
  ).bind(k, win, add, cap).first();
  return r !== null;
}

async function human(env, token, ip) {
  if (typeof token !== "string" || !token || token.length > 2048) return false;
  const r = await fetch(env.TURNSTILE_VERIFY_URL || VERIFY, { method: "POST", body: new URLSearchParams({ secret: env.TURNSTILE_SECRET, response: token, remoteip: ip }) });
  return r.ok && (await r.json()).success === true;
}

// Counters are keyed by a salted hash, so the database never holds a visitor's IP address.
async function who(env, ip) {
  const d = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(`${env.TURNSTILE_SECRET}|${ip}`));
  return [...new Uint8Array(d).slice(0, 8)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

const num = (x, lo, hi) => typeof x === "number" && Number.isFinite(x) && x >= lo && x <= hi;
const id = (x) => typeof x === "string" && /^[\w-]{8,64}$/.test(x);

async function write(kind, req, env) {
  const rawIp = req.headers.get("cf-connecting-ip") || "unknown", ip = await who(env, rawIp);
  if ((req.headers.get("content-type") || "").split(";")[0] !== "application/json") return json({ error: "bad_request" }, 415);
  const text = await req.text();
  if (text.length > 4096) return json({ error: "too_large" }, 413);
  let b;
  try { b = JSON.parse(text); } catch { return json({ error: "bad_request" }, 400); }
  if (!b || typeof b !== "object" || !id(b.idem) || !id(b.actor)) return json({ error: "bad_request" }, 400);

  const wait = { "retry-after": "60" };
  if (!(await take(env.DB, `ip:${kind}:${ip}`, MIN, 1, PER_MIN[kind])) || !(await take(env.DB, `actor:${kind}:${b.actor}`, MIN, 1, PER_MIN[kind]))) return json({ error: "rate_limited" }, 429, wait);

  const seen = await env.DB.prepare("SELECT resp FROM ledger WHERE idem=?").bind(b.idem).first(); // a retry: its token is already spent
  if (seen) return new Response(seen.resp, { headers: { "content-type": "application/json", "idempotent-replay": "1" } });

  if (!(await human(env, b.token, rawIp))) return json({ error: "bot_check_failed" }, 403);

  let resp;
  if (kind === "gift") {
    if (!num(b.gift, MIN_GIFT, MAX_GIFT) || !num(b.match ?? 0, 0, MAX_GIFT)) return json({ error: "invalid_amount", min: MIN_GIFT, max: MAX_GIFT }, 400);
    if (!(await take(env.DB, `gifts:${ip}`, DAY, 1, GIFTS_PER_IP_DAY))) return json({ error: "daily_limit" }, 429);
    const want = Math.min(b.match ?? 0, b.gift, MATCH_PER_GIFT);
    const match = want > 0 && (await take(env.DB, `match:${ip}`, DAY, want, MATCH_PER_IP_DAY)) ? want : 0;
    resp = { ok: true, match, match_denied: want > 0 && !match };
  } else {
    if (!(await take(env.DB, `appeals:${ip}`, DAY, 1, APPEALS_PER_IP_DAY))) return json({ error: "daily_limit" }, 429);
    resp = { ok: true };
  }
  const body = JSON.stringify(resp);
  await env.DB.prepare("INSERT OR IGNORE INTO ledger(idem,kind,actor,t,resp) VALUES(?,?,?,?,?)").bind(b.idem, kind, b.actor, Date.now(), body).run();
  return new Response(body, { headers: { "content-type": "application/json" } });
}

export default {
  async fetch(req, env) {
    const { pathname } = new URL(req.url);
    try {
      if (pathname === "/api/config" && req.method === "GET") return json({ sitekey: env.TURNSTILE_SITEKEY });
      const kind = pathname === "/api/gift" ? "gift" : pathname === "/api/appeal" ? "appeal" : null;
      if (!kind) return json({ error: "not_found" }, 404);
      if (req.method !== "POST") return json({ error: "method_not_allowed" }, 405, { allow: "POST" });
      return await write(kind, req, env);
    } catch (e) {
      console.error(e);
      return json({ error: "server_error" }, 500);
    }
  },
};
