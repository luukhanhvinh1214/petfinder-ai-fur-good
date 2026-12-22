// Model logic shared by the browser and the Node parity test (no DOM here).
// Every function mirrors a step in notebooks/03_models_policy.py or 02_embeddings.py; the parity test checks them.

// ---- Image resampling, byte-identical to Pillow's 8-bit Image.resize (Resample.c) ----
const PREC = 22; // Pillow PRECISION_BITS = 32 - 8 - 2
const FILTERS = {
  bicubic: [2.0, (x) => {
    const a = -0.5;
    if (x < 0) x = -x;
    if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
    if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
    return 0;
  }],
  lanczos: [3.0, (x) => {
    const sinc = (v) => (v === 0 ? 1 : Math.sin(v * Math.PI) / (v * Math.PI));
    return -3 <= x && x < 3 ? sinc(x) * sinc(x / 3) : 0;
  }],
};

function coeffs(inSize, outSize, filter) {
  const [sup0, f] = FILTERS[filter];
  const scale = inSize / outSize;
  const fs = Math.max(scale, 1);
  const support = sup0 * fs;
  const ksize = Math.ceil(support) * 2 + 1;
  const bounds = new Int32Array(outSize * 2);
  const kk = new Int32Array(outSize * ksize);
  const w = new Float64Array(ksize);
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    let ww = 0;
    const xmin = Math.max(0, Math.trunc(center - support + 0.5));
    const xmax = Math.min(inSize, Math.trunc(center + support + 0.5)) - xmin;
    for (let x = 0; x < xmax; x++) { w[x] = f((x + xmin - center + 0.5) / fs); ww += w[x]; }
    for (let x = 0; x < xmax; x++) {
      const v = ww !== 0 ? w[x] / ww : w[x];
      kk[xx * ksize + x] = v < 0 ? Math.trunc(-0.5 + v * (1 << PREC)) : Math.trunc(0.5 + v * (1 << PREC));
    }
    bounds[2 * xx] = xmin; bounds[2 * xx + 1] = xmax;
  }
  return { ksize, bounds, kk };
}

const clip8 = (s) => (s >= 2 ** 30 ? 255 : s <= 0 ? 0 : Math.floor(s / 4194304));

// src: Uint8 pixels, `ch` interleaved channels, sw x sh. Returns Uint8Array dw x dh x ch.
export function resample(src, sw, sh, ch, dw, dh, filter) {
  const H = coeffs(sw, dw, filter), V = coeffs(sh, dh, filter);
  const y0 = V.bounds[0], y1 = V.bounds[2 * dh - 2] + V.bounds[2 * dh - 1];
  const tmp = new Uint8Array(dw * (y1 - y0) * ch);
  for (let y = y0; y < y1; y++) {
    for (let xx = 0; xx < dw; xx++) {
      const xmin = H.bounds[2 * xx], xmax = H.bounds[2 * xx + 1], k = xx * H.ksize;
      for (let c = 0; c < ch; c++) {
        let s = 1 << (PREC - 1);
        for (let x = 0; x < xmax; x++) s += src[((y * sw) + x + xmin) * ch + c] * H.kk[k + x];
        tmp[((y - y0) * dw + xx) * ch + c] = clip8(s);
      }
    }
  }
  const out = new Uint8Array(dw * dh * ch);
  for (let yy = 0; yy < dh; yy++) {
    const ymin = V.bounds[2 * yy] - y0, ymax = V.bounds[2 * yy + 1], k = yy * V.ksize;
    for (let i = 0; i < dw * ch; i++) {
      let s = 1 << (PREC - 1);
      for (let y = 0; y < ymax; y++) s += tmp[(y + ymin) * dw * ch + i] * V.kk[k + y];
      out[yy * dw * ch + i] = clip8(s);
    }
  }
  return out;
}

export function rgbaToRgb(rgba) {
  const n = rgba.length / 4, out = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) { out[3 * i] = rgba[4 * i]; out[3 * i + 1] = rgba[4 * i + 1]; out[3 * i + 2] = rgba[4 * i + 2]; }
  return out;
}

// ---- pHash, identical to imagehash.phash (Pillow "L" conversion, Lanczos 32x32, DCT-II, 8x8 low band > median) ----
export function phash(rgb, w, h) {
  const L = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) L[i] = (rgb[3 * i] * 19595 + rgb[3 * i + 1] * 38470 + rgb[3 * i + 2] * 7471 + 0x8000) >> 16;
  const p = resample(L, w, h, 1, 32, 32, "lanczos");
  const N = 32, cos = (k, n) => Math.cos((Math.PI * k * (2 * n + 1)) / (2 * N));
  const A = new Float64Array(8 * N); // dct over axis 0, first 8 rows
  for (let k = 0; k < 8; k++) for (let m = 0; m < N; m++) { let s = 0; for (let n = 0; n < N; n++) s += p[n * N + m] * cos(k, n); A[k * N + m] = 2 * s; }
  const D = [];
  for (let k = 0; k < 8; k++) for (let l = 0; l < 8; l++) { let s = 0; for (let m = 0; m < N; m++) s += A[k * N + m] * cos(l, m); D.push(2 * s); }
  const srt = [...D].sort((a, b) => a - b), med = (srt[31] + srt[32]) / 2;
  let hex = "";
  for (let i = 0; i < 64; i += 4) hex += ((D[i] > med) * 8 + (D[i + 1] > med) * 4 + (D[i + 2] > med) * 2 + (D[i + 3] > med)).toString(16);
  return hex;
}

const pop32 = (x) => { x -= (x >>> 1) & 0x55555555; x = (x & 0x33333333) + ((x >>> 2) & 0x33333333); return Math.imul((x + (x >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24; };
export const hexToU32 = (h) => [parseInt(h.slice(0, 8), 16) >>> 0, parseInt(h.slice(8, 16), 16) >>> 0];
export const hamming = (a, b) => { // a, b from hexToU32; a hex string here would silently give wrong distances
  if (typeof a === "string" || typeof b === "string") throw new TypeError("hamming() takes hexToU32 words, not hex strings");
  return pop32(a[0] ^ b[0]) + pop32(a[1] ^ b[1]);
};

// Share of honest listings scoring at or below x (numpy searchsorted side="right" / n), as in notebook 03 pct().
export function pctOf(sorted, x) {
  let lo = 0, hi = sorted.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (sorted[m] <= x) lo = m + 1; else hi = m; }
  return lo / sorted.length;
}

// ---- DINOv2-small input: 224x224 bicubic, no crop, ImageNet mean/std, NCHW float32 ----
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
export function dinoInput(rgb, w, h) {
  const r = resample(rgb, w, h, 3, 224, 224, "bicubic"), n = 224 * 224, out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) out[c * n + i] = (r[3 * i + c] / 255 - MEAN[c]) / STD[c];
  return out;
}

export function l2norm(v) {
  let s = 0;
  for (const x of v) s += x * x;
  s = Math.sqrt(s) || 1;
  return Float32Array.from(v, (x) => x / s);
}

// ---- Text: the notebook's norm(), word count, and char_wb 3-5 TF-IDF (sublinear tf, smooth idf, l2) ----
export const normText = (s) => String(s ?? "").toLowerCase().replace(/[^\p{L}\p{N}_\s]/gu, " ").replace(/\s+/g, " ").trim();
export const wordCount = (s) => { const t = normText(s); return t ? t.split(" ").length : 0; };

// sklearn analyzer="char_wb", ngram_range=(3, 5): n-grams of " word ", a word shorter than n counted once.
function forEachNgram(text, fn) {
  for (const word of text.split(" ")) {
    if (!word) continue;
    if (/[\uD800-\uDFFF]/.test(word)) { // characters outside the BMP: index by code point, as Python does
      const w = Array.from(" " + word + " ");
      for (let n = 3; n <= 5; n++) {
        if (w.length <= n) { fn(w.join("")); break; }
        for (let i = 0; i + n <= w.length; i++) fn(w.slice(i, i + n).join(""));
      }
      continue;
    }
    const w = " " + word + " ", L = w.length;
    for (let n = 3; n <= 5; n++) {
      if (L <= n) { fn(w); break; }
      for (let i = 0; i + n <= L; i++) fn(w.substring(i, i + n));
    }
  }
}

export function charNgrams(text) {
  const counts = new Map();
  forEachNgram(text, (g) => counts.set(g, (counts.get(g) || 0) + 1));
  return counts;
}

// {ngrams, idf} in sklearn's column order, as exported by demo/build_data.py -> {id: Map ngram -> column, idf}
export function makeVocab({ ngrams, idf }) {
  return { id: new Map(ngrams.map((g, i) => [g, i])), idf: Float64Array.from(idf) };
}

// Gallery documents as (term id, count) lists, from data/text_index.bin (demo/build_data.py), which holds no text:
// each document is a bag of word ids, each word its n-gram ids. Yields to the page every `chunk` documents.
export async function textIndexFromWords(buf, nTerms, chunk = 1500) {
  const [nw, nd, ni, ne] = new Uint32Array(buf, 0, 4), o = 16 + 4 * (nw + nd + 2);
  const wOff = new Uint32Array(buf, 16, nw + 1), dOff = new Uint32Array(buf, 16 + 4 * (nw + 1), nd + 1);
  const wIds = new Uint16Array(buf, o, ni), dW = new Uint16Array(buf, o + 2 * ni, ne), dC = new Uint8Array(buf, o + 2 * ni + 2 * ne, ne);
  const c = new Uint16Array(nTerms), touched = [], off = new Uint32Array(nd + 1);
  let ids = new Uint16Array(1 << 22), cnt = new Uint8Array(1 << 22), m = 0;
  for (let i = 0; i < nd; i++) {
    for (let k = dOff[i]; k < dOff[i + 1]; k++) {
      for (let j = wOff[dW[k]]; j < wOff[dW[k] + 1]; j++) { const t = wIds[j]; if (!c[t]) touched.push(t); c[t] += dC[k]; }
    }
    if (m + touched.length > ids.length) {
      const a = new Uint16Array(ids.length * 2), b = new Uint8Array(ids.length * 2);
      a.set(ids); b.set(cnt); ids = a; cnt = b;
    }
    for (const k of touched) { ids[m] = k; cnt[m] = Math.min(c[k], 255); m++; c[k] = 0; }
    touched.length = 0;
    off[i + 1] = m;
    if (i % chunk === chunk - 1) await new Promise((r) => setTimeout(r, 0));
  }
  return { off, ids: ids.subarray(0, m), cnt: cnt.subarray(0, m) };
}

// Query vector: dense over the vocabulary, sublinear tf x idf, l2-normalised (sklearn TfidfVectorizer).
export function tfidfDense(text, voc) {
  const q = new Float64Array(voc.idf.length);
  let s = 0;
  for (const [g, c] of charNgrams(text)) {
    const k = voc.id.get(g);
    if (k === undefined) continue;
    q[k] = (1 + Math.log(c)) * voc.idf[k]; s += q[k] * q[k];
  }
  s = Math.sqrt(s);
  if (s > 0) for (let k = 0; k < q.length; k++) if (q[k]) q[k] /= s;
  return { q, empty: s === 0 };
}

// Cosine of the query with every gallery document; `norms` = l2 norm of each document's un-normalised tf-idf vector.
export function cosineIndexed({ q, empty }, ix, voc, norms) {
  const n = ix.off.length - 1, out = new Float32Array(n);
  if (empty) return out;
  const LN = Float64Array.from({ length: 256 }, (_, c) => (c ? 1 + Math.log(c) : 0));
  for (let d = 0; d < n; d++) {
    let s = 0;
    for (let k = ix.off[d]; k < ix.off[d + 1]; k++) { const t = ix.ids[k]; if (q[t]) s += q[t] * LN[ix.cnt[k]] * voc.idf[t]; }
    out[d] = norms[d] > 0 ? s / norms[d] : 0;
  }
  return out;
}

// Same cosine between two texts (used for the user's own earlier appeals).
export function cosineTexts(a, b, voc) {
  const A = tfidfDense(a, voc), B = tfidfDense(b, voc);
  let s = 0;
  for (let k = 0; k < A.q.length; k++) if (A.q[k] && B.q[k]) s += A.q[k] * B.q[k];
  return s;
}

// ---- Long-stay model: the exported LR (artifacts/model_ml2_y4_photo.json) ----
export function listingFeatures(f) {
  return {
    log_Age: Math.log1p(f.Age), log_Quantity: Math.log1p(f.Quantity), log_Fee: Math.log1p(f.Fee),
    VideoAmt: f.VideoAmt, PhotoAmt: f.PhotoAmt, no_photo: f.PhotoAmt > 0 ? 0 : 1, has_name: f.Name && String(f.Name).trim() ? 1 : 0,
    log_desc_words: Math.log1p(wordCount(f.Description)),
  };
}

export function scoreLongStay(spec, form, emb) {
  const x = listingFeatures(form);
  if (spec.image) {
    const m = spec.image.pca_mean, C = spec.image.pca_components;
    const e = emb || new Float32Array(m.length); // no photo: zero vector, as in training
    C.forEach((row, i) => { let s = 0; for (let j = 0; j < row.length; j++) s += (e[j] - m[j]) * row[j]; x["e" + i] = s; });
  }
  let z = spec.intercept;
  for (const [c, v] of Object.entries(spec.numeric)) z += ((x[c] - v.mean) / v.scale) * v.w;
  for (const [c, d] of Object.entries(spec.categorical)) {
    const k = String(form[c]);
    z += k in d ? d[k] : d.__other__ ?? 0;
  }
  return 1 / (1 + Math.exp(-z));
}

// ---- Appeal items: profile flags x sourced prices (notebook section 9) ----
// [default, cap] in RM. Type: dog=1, cat=2. Gender: male=1, female=2, group=3 (priced as female).
export const PRICES = {
  vaccine: { 1: [60, 100], 2: [50, 80] }, deworm: { 1: [5, 20], 2: [5, 20] }, check: { 1: [30, 80], 2: [30, 80] },
  spay: { "1,1": [180, 300], "1,2": [180, 300], "2,1": [120, 150], "2,2": [120, 200] },
};

export function appealItems(f) {
  const items = [], q = Math.max(1, f.Quantity | 0), T = f.Type;
  const add = (key, label, [p, cap]) => items.push({ key, label, price: p * q, cap: cap * q });
  if (f.Vaccinated === 2) add("vaccine", "Vaccine (one dose)", PRICES.vaccine[T]);
  if (f.Dewormed === 2) add("deworm", "Deworming", PRICES.deworm[T]);
  if (f.Sterilized === 2 && f.Age >= 4) add("spay", f.Gender === 1 ? "Neuter" : "Spay", PRICES.spay[`${T},${f.Gender === 1 ? 1 : 2}`]);
  if (f.Health > 1) add("check", "Vet check", PRICES.check[T]);
  return items;
}

// ---- Off-platform payment rule (a plain rule, not a model): links, bank details, phone numbers ----
export const CONTACT_RULES = {
  link: /https?:\/\/|www\.|wa\.me|bit\.ly|\.com\b|\.my\b/i,
  bank: /\b(?:maybank|cimb|public bank|rhb|hong leong|bank islam|ambank|bsn|akaun|account no|acc no|bank in|banking in)\b/i,
  phone: /(?:\+?6?01\d[\s-]?\d{3,4}[\s-]?\d{3,4})|(?:\b0\d{1,2}[\s-]?\d{3,4}[\s-]?\d{4}\b)/,
};
export const contactFlags = (text) => Object.entries(CONTACT_RULES).filter(([, re]) => re.test(text || "")).map(([k]) => k);
