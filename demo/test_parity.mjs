// Parity of the browser code (public/ml.js) with the Python notebook, on Pillow-decoded pixels.
// Run after demo/build_data.py:  node demo/test_parity.mjs
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import * as ml from "./public/ml.js";

const root = new URL("../", import.meta.url), at = (p) => new URL(p, root);
const fx = JSON.parse(readFileSync(at("artifacts/demo_fixtures/fixtures.json"), "utf8"));
const spec = JSON.parse(readFileSync(at("demo/public/models/ml2_photo.json"), "utf8"));
const sha = (b) => createHash("sha256").update(b).digest("hex");
let fail = 0;
const check = (name, ok, detail) => { console.log(`${ok ? "PASS" : "FAIL"} ${name}: ${detail}`); fail += !ok; };

// 1. Image resampling and pHash
let bic = 0, lan = 0, phLocal = 0, phKaggle = 0;
for (const f of fx.images) {
  const rgb = new Uint8Array(readFileSync(at(`artifacts/demo_fixtures/${f.pet}.rgb`)));
  bic += sha(ml.resample(rgb, f.w, f.h, 3, 224, 224, "bicubic")) === f.sha_bicubic224;
  const L = new Uint8Array(f.w * f.h);
  for (let i = 0; i < L.length; i++) L[i] = (rgb[3 * i] * 19595 + rgb[3 * i + 1] * 38470 + rgb[3 * i + 2] * 7471 + 0x8000) >> 16;
  lan += sha(ml.resample(L, f.w, f.h, 1, 32, 32, "lanczos")) === f.sha_lanczos32_L;
  const h = ml.phash(rgb, f.w, f.h);
  phLocal += h === f.phash_local;
  phKaggle += ml.hamming(ml.hexToU32(h), ml.hexToU32(f.phash_kaggle)) === 0;
}
const n = fx.images.length;
check("bicubic 224x224 byte-identical to Pillow", bic === n, `${bic}/${n}`);
check("Lanczos 32x32 byte-identical to Pillow", lan === n, `${lan}/${n}`);
check("pHash equal to imagehash (local)", phLocal === n, `${phLocal}/${n}`);
check("pHash equal to the notebook's Kaggle run", phKaggle >= n - 1, `${phKaggle}/${n}`);

// 2. Long-stay model
let dmax = 0;
for (const r of fx.lr) dmax = Math.max(dmax, Math.abs(ml.scoreLongStay(spec, r, r.emb ? Float32Array.from(r.emb) : null) - r.p));
check("long-stay probability vs Python", dmax < 1e-5, `max |diff| ${dmax.toExponential(2)} on ${fx.lr.length} listings`);

// 3. Words and contact rule, on every real description
let wd = 0;
fx.words_py.forEach((w, i) => { wd += ml.wordCount(fx.desc[i]) !== w; });
check("word count vs Python norm()", wd === 0, `${wd} differ of ${fx.words_py.length}`);
for (const [k, re] of Object.entries(ml.CONTACT_RULES)) {
  const rate = fx.desc.filter((d) => re.test(d)).length / fx.desc.length;
  check(`contact rule "${k}" vs Python regex`, Math.abs(rate - fx.contact_rates[k]) < 1e-9, `JS ${(100 * rate).toFixed(3)}% vs Python ${(100 * fx.contact_rates[k]).toFixed(3)}%`);
}

// 4. Text TF-IDF cosine
const voc = ml.makeVocab(JSON.parse(readFileSync(at("demo/public/models/text_idf.json"), "utf8")));
const tg = JSON.parse(readFileSync(at("demo/public/data/text_gallery.json"), "utf8"));
const tb = readFileSync(at("demo/public/data/text_index.bin"));
const t0 = Date.now(), ix = await ml.textIndexFromWords(tb.buffer.slice(tb.byteOffset, tb.byteOffset + tb.byteLength), voc.idf.length), tIndex = Date.now() - t0;
let ds = 0, dm = 0, tq = 0;
for (const q of fx.text) {
  const t1 = Date.now(), c = ml.cosineIndexed(ml.tfidfDense(ml.normText(q.text), voc), ix, voc, tg.norm);
  tq += Date.now() - t1;
  ds = Math.max(ds, Math.abs(c[q.src] - q.cos_src));
  dm = Math.max(dm, Math.abs(Math.max(...c) - q.cos_max));
}
check("text cosine to source vs sklearn", ds < 1e-4, `max |diff| ${ds.toExponential(2)}`);
check("best text match vs sklearn", dm < 1e-4, `max |diff| ${dm.toExponential(2)}; index ${tIndex} ms, ${(tq / fx.text.length).toFixed(0)} ms per query`);

// 5. Appeal rule spot check against notebook section 9 (cat, unvaccinated, not dewormed, 6 months, female, unsterilised, healthy)
const it = ml.appealItems({ Type: 2, Vaccinated: 2, Dewormed: 2, Sterilized: 2, Age: 6, Gender: 2, Health: 1, Quantity: 1 });
check("appeal items", it.map((i) => `${i.key}:${i.price}`).join(",") === "vaccine:50,deworm:5,spay:120", JSON.stringify(it.map((i) => [i.key, i.price, i.cap])));
process.exit(fail ? 1 : 0);
