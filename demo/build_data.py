"""Build the demo's data and policy files from the starter data, the notebook outputs and the int8 browser model.

demo/public/data/ is derived from competition data: it is served only by the judging demo and must never be
committed to a public repository (see .gitignore). Run after tools/export_dinov2_onnx.py:
    .venv/Scripts/python.exe -I demo/build_data.py
Also writes the shipped-model evaluation (artifacts/b6_*.csv) and the Node parity fixtures (artifacts/demo_fixtures/).
"""
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
ADO, ART, PUB = ROOT / "data" / "petfinder-adoption-prediction", ROOT / "artifacts", ROOT / "demo" / "public"
DATA, MOD, FIX = PUB / "data", PUB / "models", ART / "demo_fixtures"
for d in (DATA / "photos", MOD, FIX):
    d.mkdir(parents=True, exist_ok=True)
sha = lambda b: hashlib.sha256(b).hexdigest()


def norm(s):  # notebook 03 norm()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(s).lower())).strip()


def dump(name, obj):
    (DATA / name).write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


tr, te = pd.read_csv(ADO / "train" / "train.csv"), pd.read_csv(ADO / "test" / "test.csv")
breeds, colors, states = (pd.read_csv(ADO / f) for f in ["breed_labels.csv", "color_labels.csv", "state_labels.csv"])
dump("labels.json", {"breeds": breeds.values.tolist(), "colors": colors.values.tolist(), "states": states.values.tolist()})

# ---- 1. Text duplicate check: char TF-IDF fitted exactly as in notebook 03 section 5b ----
allt = pd.concat([tr[["PetID", "Description", "RescuerID"]], te[["PetID", "Description", "RescuerID"]]])
allt["norm"] = allt.Description.fillna("").map(norm)
T = allt[allt.norm.str.split().str.len() >= 10].reset_index(drop=True)
kw = dict(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, dtype=np.float32)
tf = TfidfVectorizer(**kw)
TG = tf.fit_transform(T.norm)
raw = TfidfVectorizer(norm=None, **kw).fit_transform(T.norm)
tnorm = np.sqrt(raw.multiply(raw).sum(1)).A1
TR, same_text = T.RescuerID.values, pd.factorize(T.norm)[0]
tnull = np.empty(len(T))
for s in range(0, len(T), 1024):
    r = np.arange(s, min(s + 1024, len(T)))
    S = (TG[r] @ TG.T).toarray()
    S[(TR[r][:, None] == TR[None, :]) | (same_text[r][:, None] == same_text[None, :])] = -np.inf
    tnull[r] = S.max(1)
tthr = float(np.quantile(tnull, 0.99))
vocab = tf.vocabulary_
# Arrays in sklearn's column order: a JSON object would not do, since JS lists all-digit keys such as "123" first.
(MOD / "text_idf.json").write_text(json.dumps({"ngrams": sorted(vocab, key=vocab.get), "idf": [round(float(x), 6) for x in tf.idf_]},
                                              ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
# The public demo gets no description text: each description is a bag of word ids (sorted, so no word order), each word
# a list of n-gram ids. char_wb n-grams never cross a space, so a document's words add up to its exact n-gram counts.
an = tf.build_analyzer()
wid, w_ids, w_off = {}, [], [0]
for w in sorted({w for t in T.norm for w in t.split()}):
    g = [vocab[x] for x in an(w) if x in vocab]
    if g:
        wid[w] = len(wid); w_ids += g; w_off.append(len(w_ids))
d_w, d_c, d_off = [], [], [0]
for t in T.norm:
    c = Counter(wid[w] for w in t.split() if w in wid)
    d_w += sorted(c); d_c += [c[k] for k in sorted(c)]; d_off.append(len(d_w))
DW = csr_matrix((d_c, d_w, d_off), shape=(len(T), len(wid))) @ csr_matrix((np.ones(len(w_ids)), w_ids, w_off), shape=(len(wid), len(vocab)))
counts = CountVectorizer(analyzer="char_wb", ngram_range=(3, 5), vocabulary=vocab).fit_transform(T.norm)
assert (DW != counts).nnz == 0 and counts.max() < 256 and len(vocab) < 2**16 and len(wid) < 2**16, "word index differs from the text"
(DATA / "text_index.bin").write_bytes(b"".join(np.array(a, t).tobytes() for a, t in [
    ([len(wid), len(T), len(w_ids), len(d_w)], np.uint32), (w_off, np.uint32), (d_off, np.uint32), (w_ids, np.uint16), (d_w, np.uint16), (d_c, np.uint8)]))
dump("text_gallery.json", {"pet": T.PetID.tolist(), "norm": [round(float(x), 5) for x in tnorm]})
print(f"text index: {len(wid)} words, {len(d_w)} document entries, equal to the text's n-gram counts")
print(f"text: {len(T)} docs, vocab {len(vocab)}, threshold {tthr:.4f}, honest held {(tnull >= tthr).mean():.4f}")

# ---- 2. Photo duplicate check with the shipped 8-bit model (notebook 03 section 5 logic) ----
im = pd.read_csv(ART / "emb" / "images.csv")
E8 = np.load(ART / "emb_onnx" / "img_dinov2_s_w8.npy").astype(np.float32)
E16 = np.load(ART / "emb" / "img_dinov2_s.npy").astype(np.float32)
resc = pd.concat([tr[["PetID", "RescuerID"]], te[["PetID", "RescuerID"]]]).set_index("PetID").RescuerID
gidx = im.index[im.set.isin(["train_main", "test_main"]) & im.ok].values
G = im.loc[gidx].reset_index(drop=True)
gpos = pd.Series(np.arange(len(G)), index=G.key)
gR = resc[G.key].values
qidx = im.index[im.set.isin(["synthetic", "photo2"]) & im.ok].values
qsrc = gpos.reindex(im.src[qidx]).values
qidx, qsrc = qidx[~np.isnan(qsrc)], qsrc[~np.isnan(qsrc)].astype(int)
Q = im.loc[qidx].reset_index(drop=True)
qlabel = np.where(Q["set"] == "photo2", "photo2", Q["transform"])
bits = lambda h: np.array([int(x, 16) for x in h], dtype=np.uint64)
gh, qh = bits(G.phash), bits(Q.phash)
known = set()
for s in range(0, len(G), 2048):
    i, j = np.nonzero(np.bitwise_count(gh[s:s + 2048, None] ^ gh[None, :]) <= 6)
    known |= {(a + s, b) for a, b in zip(i, j) if a + s != b}


def null_of(score_g):
    null = np.empty(len(G))
    for s in range(0, len(G), 1024):
        r = np.arange(s, min(s + 1024, len(G)))
        S = score_g(r).astype(np.float32)
        S[gR[r][:, None] == gR[None, :]] = -np.inf
        for a, b in known:
            if s <= a < s + 1024:
                S[a - s, b] = -np.inf
        null[r] = S.max(1)
    return null


def pick_thr(null, rate=0.01):
    s = np.sort(null)
    vals = np.unique(s)
    return vals[(1 - np.searchsorted(s, vals, side="left") / len(s)) <= rate].min()


pct = lambda x, null: np.searchsorted(np.sort(null), x, side="right") / len(null)
# gallery stored as int8 with one scale per row; the browser compares a float query against this
scale = np.abs(E8[gidx]).max(1) / 127
G8 = np.round(E8[gidx] / scale[:, None]).astype(np.int8)
GA = G8.astype(np.float32) * scale[:, None]
print(f"gallery int8 storage: max |cos error| {np.abs((GA * E8[gidx]).sum(1) - (E8[gidx] ** 2).sum(1)).max():.5f}")
null_p = null_of(lambda r: -np.bitwise_count(gh[r, None] ^ gh[None, :]).astype(np.float32))
q_p = -np.bitwise_count(qh ^ gh[qsrc]).astype(np.float32)
rows = []
for name, EM in [("notebook (PyTorch fp16)", E16), ("shipped (8-bit ONNX, int8-stored gallery)", None)]:
    GX = EM[gidx] if EM is not None else GA
    QX = EM[qidx] if EM is not None else E8[qidx]
    null_d = null_of(lambda r: GX[r] @ GX.T)
    q_d = (QX * GX[qsrc]).sum(1)
    null_c = np.maximum(pct(null_p, null_p), pct(null_d, null_d))
    thr_c = pick_thr(null_c)
    hit_c = np.maximum(pct(q_p, null_p), pct(q_d, null_d)) >= thr_c
    thr_d = pick_thr(null_d)
    hit_d = q_d >= thr_d
    syn = qlabel != "photo2"
    rows.append({"model": name, "dino_thr": thr_d, "dino_recall_7_edits": hit_d[syn].mean(), "dino_photo2": hit_d[~syn].mean(),
                 "combo_recall_7_edits": hit_c[syn].mean(), "combo_photo2": hit_c[~syn].mean(),
                 "combo_hold_rate": (null_c >= thr_c).mean(), **{f"combo_{e}": hit_c[qlabel == e].mean() for e in
                                                                 ["crop", "rotate", "flip", "jpeg", "screenshot", "color", "combo"]}})
shipped = pd.DataFrame(rows)
print(shipped.round(4).T.to_string())
shipped.to_csv(ART / "b6_shipped_dup_recall.csv", index=False)
(DATA / "gallery_img.bin").write_bytes(G8.tobytes())
(DATA / "gallery_scale.bin").write_bytes(scale.astype(np.float32).tobytes())
dump("gallery_meta.json", {"pet": G.key.tolist(), "phash": G.phash.tolist()})
dup_policy = {"phash_null_sorted": np.sort(null_p).astype(int).tolist(),
              "dino_null_sorted": [round(float(x), 6) for x in np.sort(null_d)], "combo_thr": float(thr_c),
              "text_thr": tthr, "text_min_words": 10, "honest_hold_rate": float((null_c >= thr_c).mean())}

# ---- 3. Long-stay model: shipped JSON, badge threshold, parity of int8 vs notebook photo vectors ----
spec_bytes = (ART / "model_ml2_y4_photo.json").read_bytes()
(MOD / "ml2_photo.json").write_bytes(spec_bytes)
spec = json.loads(spec_bytes)


def features(d):
    X = pd.DataFrame({"log_Age": np.log1p(d.Age), "log_Quantity": np.log1p(d.Quantity), "log_Fee": np.log1p(d.Fee),
                      "VideoAmt": d.VideoAmt, "PhotoAmt": d.PhotoAmt, "no_photo": (d.PhotoAmt == 0).astype(int), "has_name": d.Name.notna().astype(int),
                      "log_desc_words": np.log1p(d.Description.fillna("").map(norm).str.split().str.len())})
    for c in spec["categorical"]:
        X[c] = d[c].values
    return X.reset_index(drop=True)


def score(d, E):
    X = features(d)
    Z = (E - np.array(spec["image"]["pca_mean"])) @ np.array(spec["image"]["pca_components"]).T
    for i in range(Z.shape[1]):
        X[f"e{i}"] = Z[:, i]
    z = np.full(len(X), spec["intercept"])
    for c, v in spec["numeric"].items():
        z += (X[c].values - v["mean"]) / v["scale"] * v["w"]
    for c, m in spec["categorical"].items():
        z += X[c].astype(int).astype(str).map(m).fillna(m.get("__other__", 0.0)).values
    return 1 / (1 + np.exp(-z))


def photo_rows(d, EM):
    out = np.zeros((len(d), 384), np.float32)
    has = d.PetID.isin(gpos.index).values
    out[has] = EM[gidx][gpos[d.PetID[has]].values]
    return out


p16, p8 = score(tr, photo_rows(tr, E16)), score(tr, photo_rows(tr, E8))
need = ((tr.Vaccinated == 2) | (tr.Dewormed == 2) | ((tr.Sterilized == 2) & (tr.Age >= 4)) | (tr.Health > 1)).values
elig = need & (tr.PhotoAmt > 0).values  # a badge needs an appeal and a photo (notebook 03 section 6, shipped rule)
share = 0.10 / elig.mean()  # badges = 10% of listings, all given to eligible pets
tau = float(np.quantile(p8[elig], 1 - share))
from sklearn.metrics import roc_auc_score
print(f"long-stay P, shipped vs notebook photo vectors: mean |diff| {np.abs(p8 - p16).mean():.4f}, max {np.abs(p8 - p16).max():.4f}, "
      f"rank corr {pd.Series(p8).corr(pd.Series(p16), method='spearman'):.4f}, in-sample AUC {roc_auc_score(tr.AdoptionSpeed == 4, p8):.4f} vs {roc_auc_score(tr.AdoptionSpeed == 4, p16):.4f}")
print(f"badge threshold {tau:.4f}: top {share:.1%} of pets with an appeal and a photo")
onnx_bytes = (MOD / "dinov2_small_w8.onnx").read_bytes()
policy = {"dup": dup_policy, "badge": {"threshold": tau, "cap_per_rescuer": 3, "share_of_listings": 0.10, "photo_required": True,
                                      "share_of_appeals": share},
          "fees": {"card_pct": 0.03, "card_fixed": 1.0, "min_gift": 5},
          "sha256": {"ml2_photo.json": sha(spec_bytes), "dinov2_small_w8.onnx": sha(onnx_bytes)}}
# Sponsor Pro: the segments notebook 03 section 12 lets a paying sponsor target, with its numbers.
# The 10% fee to PetFinder.my is an assumption, not a measured or sourced price.
SID = {"Selangor": 41326, "Kuala Lumpur": 41401, "Penang": 41327, "Johor": 41336, "Perak": 41330}
seg = pd.read_csv(ART / "s5_segment_policy.csv")
b4 = pd.read_csv(ART / "b4_policy.csv", index_col=0)
policy["premium"] = {"fee_pct": 0.10, "min_eligible": 300, "national_hit": round(float(b4.hit[b4.index.str.startswith("shipped")].iloc[0]), 3),
                     "segments": [{"type": 1 if r.segment.startswith("dog") else 2, "state": SID[r.segment.split(", ")[1]],
                                   "eligible": int(r.eligible_pets), "model": round(r.model, 3), "oldest": round(r.oldest, 3),
                                   "random": round(r.random, 3), "vs_national": round(r.vs_national_rule, 3), "se_national": round(r.se_national, 3)}
                                  for r in seg[seg.offered].itertuples()]}
(MOD / "policy.json").write_text(json.dumps(policy, separators=(",", ":")), encoding="utf-8")
print("sha256", {k: v[:16] for k, v in policy["sha256"].items()})

# ---- 4. Seed appeals: test-set pets (no outcome labels) with an unmet care need ----
bname = dict(zip(breeds.BreedID, breeds.BreedName))
sname = dict(zip(states.StateID, states.StateName))
te_need = ((te.Vaccinated == 2) | (te.Dewormed == 2) | ((te.Sterilized == 2) & (te.Age >= 4)) | (te.Health > 1))
words = te.Description.fillna("").map(norm).str.split().str.len()
ok_name = te.Name.fillna("").str.fullmatch(r"[A-Za-z][A-Za-z ]{1,14}")
cand = te[te_need & te.PetID.isin(gpos.index) & ok_name & (te.Quantity == 1) & words.between(15, 150)].copy()
cand["lang"] = cand.Description.map(lambda s: "chinese" if re.search(r"[\u4e00-\u9fff]", s) else
                                    "malay" if len({"dan", "untuk", "yang", "ini", "sangat", "kucing", "anjing", "boleh"} & set(norm(s).split())) >= 2 else "english")
rng = np.random.default_rng(7)
pick = []
for t, n in [(1, 16), (2, 16)]:
    c = cand[(cand.Type == t) & (cand.lang == "english")]
    pick += list(c.PetID.values[rng.choice(len(c), n, replace=False)])
for lg in ["malay", "chinese"]:
    c = cand[cand.lang == lg]
    pick += list(c.PetID.values[rng.choice(len(c), min(2, len(c)), replace=False)])
S = te.set_index("PetID").loc[pick].reset_index()
S["p"] = score(S, photo_rows(S, E8))
cnt, badge = {}, []
for i in np.argsort(-S.p.values):
    r = S.RescuerID[i]
    ok = S.p[i] >= tau and cnt.get(r, 0) < 3
    cnt[r] = cnt.get(r, 0) + ok
    badge.append((i, ok))
S["badge"] = pd.Series(dict(badge))
PRICE = {"vaccine": {1: 60, 2: 50}, "deworm": {1: 5, 2: 5}, "check": {1: 30, 2: 30}}
SPAY = {(1, 1): 180, (1, 2): 180, (2, 1): 120, (2, 2): 120}
seed = []
for _, r in S.iterrows():
    shutil.copyfile(ADO / "test_images" / f"{r.PetID}-1.jpg", DATA / "photos" / f"{r.PetID}.jpg")
    seed.append({"id": r.PetID, "Name": r.Name.strip(), "Type": int(r.Type), "Age": int(r.Age), "Gender": int(r.Gender),
                 "Breed1": int(r.Breed1), "breed": bname.get(r.Breed1, "Mixed"), "State": int(r.State), "state": sname[r.State],
                 "Quantity": 1, "Fee": int(r.Fee), "Vaccinated": int(r.Vaccinated), "Dewormed": int(r.Dewormed),
                 "Sterilized": int(r.Sterilized), "Health": int(r.Health), "Description": r.Description.strip()[:900],
                 "rescuer": "R-" + sha(r.RescuerID.encode())[:6], "p": round(float(r.p), 4), "badge": bool(r.badge)})
dump("appeals_seed.json", seed)
print(f"seed appeals: {len(seed)}, badged {S.badge.sum()}, languages {S.PetID.map(cand.set_index('PetID').lang).value_counts().to_dict()}")

# ---- 5. Parity fixtures for demo/test_parity.mjs (local only) ----
fx = []
for p in list(S.PetID[:12]) + list(G.key.sample(28, random_state=1)):
    path = ROOT / "data" / G.path[gpos[p]]
    rgb = Image.open(path).convert("RGB")
    a = np.asarray(rgb)
    (FIX / f"{p}.rgb").write_bytes(a.tobytes())
    fx.append({"pet": p, "path": G.path[gpos[p]], "w": rgb.width, "h": rgb.height, "phash_kaggle": G.phash[gpos[p]],
               "phash_local": str(imagehash.phash(rgb)), "emb8": E8[gidx[gpos[p]]].round(5).tolist(),
               "sha_bicubic224": sha(np.asarray(rgb.resize((224, 224), Image.BICUBIC)).tobytes()),
               "sha_lanczos32_L": sha(np.asarray(rgb.convert("L").resize((32, 32), Image.LANCZOS)).tobytes())})
lr_rows = tr.sample(300, random_state=0)
E_lr = photo_rows(lr_rows, E8)
cols = ["Age", "Quantity", "Fee", "VideoAmt", "PhotoAmt", "Name", "Description"] + list(spec["categorical"])
lr_fx = [{**{c: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for c, v in r[cols].items()},
          "emb": (E_lr[i].round(6).tolist() if E_lr[i].any() else None), "p": float(pp)}
         for i, ((_, r), pp) in enumerate(zip(lr_rows.iterrows(), score(lr_rows, E_lr)))]
syn_t = pd.read_csv(ART / "emb" / "texts_synthetic.csv").sample(60, random_state=0)
tpos = pd.Series(np.arange(len(T)), index=T.PetID)
syn_t = syn_t[syn_t.src.isin(tpos.index)]
QV = tf.transform(syn_t.text.map(norm))
txt_fx = [{"text": t, "src": int(tpos[s]), "cos_src": float(QV[i].multiply(TG[tpos[s]]).sum()),
           "cos_max": float((QV[i] @ TG.T).max())} for i, (t, s) in enumerate(zip(syn_t.text, syn_t.src))]
desc = allt.Description.fillna("").tolist()
py_rates = {k: float(pd.Series(desc).str.contains(p, regex=True).mean()) for k, p in {
    "link": r"(?i)https?://|www\.|wa\.me|bit\.ly|\.com\b|\.my\b",
    "bank": r"(?i)\b(?:maybank|cimb|public bank|rhb|hong leong|bank islam|ambank|bsn|akaun|account no|acc no|bank in|banking in)\b",
    "phone": r"(?:\+?6?01\d[\s-]?\d{3,4}[\s-]?\d{3,4})|(?:\b0\d{1,2}[\s-]?\d{3,4}[\s-]?\d{4}\b)"}.items()}
(FIX / "fixtures.json").write_text(json.dumps({"images": fx, "lr": lr_fx, "text": txt_fx, "desc": desc, "contact_rates": py_rates,
                                               "words_py": [len(norm(d).split()) for d in desc[:3000]]}, ensure_ascii=False), encoding="utf-8")
print(f"contact rule rates on {len(desc)} real descriptions: {py_rates}")
print("sizes MB:", {f.name: round(f.stat().st_size / 2**20, 2) for f in sorted(list(DATA.glob("*.*")) + list(MOD.glob("*.*")))})
