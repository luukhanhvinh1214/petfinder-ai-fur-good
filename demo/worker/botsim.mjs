// Bot and false-block simulation. It only ever talks to our own Worker on localhost (never petfinder.my).
//   terminal 1:  npm run dev                       (Worker on :8787, Cloudflare's always-pass Turnstile test secret)
//   terminal 2:  npx wrangler dev --port 8788 --persist-to .wrangler/state-b --var TURNSTILE_SECRET:2x0000000000000000000000000000000AA
//                (same Worker with the always-fail test secret, to check that a bad token is refused)
//   then:        node worker/botsim.mjs [http://127.0.0.1:8787] [http://127.0.0.1:8788]
// Local dev trusts the cf-connecting-ip header so one machine can play many IPs; on Cloudflare the header is set by the edge.
import { writeFileSync } from "node:fs";
import { randomUUID } from "node:crypto";

const [OK_URL = "http://127.0.0.1:8787", BAD_URL = "http://127.0.0.1:8788"] = process.argv.slice(2);
const TOKEN = "XXXX.DUMMY.TOKEN.XXXX"; // what Cloudflare's test widget issues
const run = Math.floor(Math.random() * 200) + 20; // fresh IP block each run, so counters from earlier runs do not leak in
const ip = (n) => `10.${run}.${Math.floor(n / 250)}.${n % 250 + 1}`;
const req = async (base, kind, body, ipAddr, extra = {}) => {
  const r = await fetch(`${base}/api/${kind}`, { method: "POST", headers: { "content-type": "application/json", "cf-connecting-ip": ipAddr, ...extra.headers }, body: extra.raw ?? JSON.stringify({ idem: randomUUID(), actor: randomUUID(), token: TOKEN, ...body }) });
  return { status: r.status, replay: r.headers.get("idempotent-replay") === "1", body: await r.json().catch(() => null) };
};
const gift = (ipAddr, o = {}, base = OK_URL) => req(base, "gift", { gift: 20, match: 0, ...o }, ipAddr);
const appeal = (ipAddr, o = {}) => req(OK_URL, "appeal", { held: false, ...o }, ipAddr);
const tally = (rs) => rs.reduce((t, r) => ((t[r.status] = (t[r.status] || 0) + 1), t), {});
const out = {};

// 1. Legitimate people, one IP each: one appeal and two gifts (the first matched).
{
  const rs = [];
  for (let i = 0; i < 200; i++) { const a = randomUUID(), p = ip(i); rs.push(await appeal(p, { actor: a }), await gift(p, { actor: a, match: 20 }), await gift(p, { actor: a })); }
  out.legit_own_ip = { people: 200, requests: rs.length, blocked: rs.filter((r) => r.status !== 200).length, statuses: tally(rs) };
}

// 2. Legitimate people behind one shared IP (office, campus, café) in the same minute: one appeal and one gift each.
out.legit_shared_ip = [];
for (const [k, size] of [[1000, 5], [1001, 10], [1002, 20]]) {
  const p = ip(k), people = [];
  for (let i = 0; i < size; i++) { const a = randomUUID(); people.push([await appeal(p, { actor: a }), await gift(p, { actor: a })]); }
  const hurt = people.filter((x) => x.some((r) => r.status !== 200)).length;
  out.legit_shared_ip.push({ people: size, people_with_a_blocked_request: hurt, share: +(hurt / size).toFixed(2) });
}

// 3. Bot without a token, 500 gifts of RM20 from one IP, a new actor each time.
{
  const rs = []; for (let i = 0; i < 500; i++) rs.push(await req(OK_URL, "gift", { gift: 20, token: undefined }, ip(2000)));
  out.bot_no_token = { requests: 500, accepted: rs.filter((r) => r.status === 200).length, statuses: tally(rs) };
}

// 4. Bot with tokens that fail verification (the Worker started with Cloudflare's always-fail secret).
try {
  const rs = []; for (let i = 0; i < 20; i++) rs.push(await gift(ip(2100 + i), {}, BAD_URL));
  out.bot_bad_token = { requests: 20, accepted: rs.filter((r) => r.status === 200).length, statuses: tally(rs) };
} catch (e) { out.bot_bad_token = { skipped: `no Worker on ${BAD_URL}` }; }

// 5. Card tester that solves the challenge: 500 gifts of RM5 (the minimum) in a burst.
{
  const one = [], many = [];
  for (let i = 0; i < 500; i++) one.push(await gift(ip(3000), { gift: 5 }));
  for (let i = 0; i < 500; i++) many.push(await gift(ip(3100 + (i % 50)), { gift: 5 })); // the same burst spread over 50 IPs
  out.card_tester_solved_tokens = { burst: 500, one_ip_accepted: one.filter((r) => r.status === 200).length, fifty_ips_accepted: many.filter((r) => r.status === 200).length };
}

// 6. Sponsor drain: solved tokens, asking for the largest match on every gift.
{
  const one = [], many = [];
  for (let i = 0; i < 10; i++) one.push(await gift(ip(4000), { gift: 500, match: 500 }));
  for (let k = 0; k < 50; k++) for (let i = 0; i < 4; i++) many.push(await gift(ip(4100 + k), { gift: 500, match: 500 }));
  const sum = (rs) => rs.reduce((s, r) => s + (r.body?.match || 0), 0);
  out.sponsor_drain = { one_ip_match_rm: sum(one), one_ip_gifts_with_match_denied: one.filter((r) => r.body?.match_denied).length, fifty_ips_match_rm: sum(many) };
}

// 7. Retries: the same idempotency key sent five times.
{
  const a = randomUUID(), idem = randomUUID(), rs = [];
  for (let i = 0; i < 5; i++) rs.push(await gift(ip(5000), { actor: a, idem, gift: 50, match: 50, token: i ? "spent" : TOKEN }));
  out.retry_same_key = { sent: 5, ok: rs.filter((r) => r.status === 200).length, replays: rs.filter((r) => r.replay).length, match_values: [...new Set(rs.map((r) => r.body.match))] };
}

// 8. Malformed requests: every one must be refused with a 4xx, none may crash the Worker.
{
  const bad = [["gift of RM1", gift(ip(6000), { gift: 1 })], ["gift of RM5001", gift(ip(6001), { gift: 5001 })], ["gift as text", gift(ip(6002), { gift: "20" })],
    ["negative gift", gift(ip(6003), { gift: -20 })], ["negative match", gift(ip(6004), { match: -5 })], ["no idempotency key", gift(ip(6005), { idem: undefined })],
    ["bad actor id", gift(ip(6006), { actor: "x" })], ["JSON array", req(OK_URL, "gift", {}, ip(6007), { raw: "[1]" })], ["not JSON", req(OK_URL, "gift", {}, ip(6008), { raw: "{{" })],
    ["9 kB body", req(OK_URL, "gift", {}, ip(6009), { raw: JSON.stringify({ pad: "x".repeat(9000) }) })], ["text/plain", req(OK_URL, "gift", {}, ip(6010), { raw: "{}", headers: { "content-type": "text/plain" } })],
    ["token of 5 kB", gift(ip(6011), { token: "t".repeat(5000) })]];
  const rs = await Promise.all(bad.map(([, p]) => p));
  const get = await fetch(`${OK_URL}/api/gift`, { headers: { "cf-connecting-ip": ip(6012) } });
  out.malformed = { cases: bad.length + 1, refused_4xx: rs.filter((r) => r.status >= 400 && r.status < 500).length + (get.status === 405), server_errors: rs.filter((r) => r.status >= 500).length, statuses: Object.fromEntries(bad.map(([n], i) => [n, rs[i].status]).concat([["GET", get.status]])) };
}

writeFileSync(new URL("../../artifacts/b7_bot_sim.json", import.meta.url), JSON.stringify({ date: new Date().toISOString().slice(0, 10), worker_limits: "10 gifts/min and 6 appeals/min per IP and per actor; 50 gifts and 20 appeals per IP per day; match RM100 per gift, RM300 per IP per day; gift RM5-5000", ...out }, null, 2));
console.log(JSON.stringify(out, null, 1));
