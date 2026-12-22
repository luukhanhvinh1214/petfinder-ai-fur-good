# %% [markdown]
# # 03: long-stay model, near-duplicate check, match policy, money
# Uses the frozen folds from notebook 01 (`folds_b1.csv`) and the embeddings from notebook 02 (`emb/`).
# Local: `.venv/Scripts/python.exe -I notebooks/03_models_policy.py`. CPU only, a few minutes.

# %%
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

KAGGLE = Path("/kaggle/working").exists()
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
ART = Path("/kaggle/working/artifacts") if KAGGLE else ROOT / "artifacts"
DATA = next(Path("/kaggle/input").glob("*/petfinder-adoption-prediction")).parent if KAGGLE else ROOT / "data"
EMB = next(Path("/kaggle/input").glob("*/emb"), ART / "emb") if KAGGLE else ART / "emb"
ADO = DATA / "petfinder-adoption-prediction"
SEEDS, K = range(5), 5
rng0 = np.random.default_rng(0)


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(s).lower())).strip()


df = pd.read_csv(ADO / "train" / "train.csv")
fo = pd.read_csv(ART / "folds" / "folds_b1.csv")
assert (fo.PetID.values == df.PetID.values).all()
df["group_dup"] = fo.group_dup
F = fo[[f"fold_dup_s{s}" for s in SEEDS]].to_numpy()
df["y4"] = (df.AdoptionSpeed == 4).astype(int)
df["y30"] = (df.AdoptionSpeed >= 3).astype(int)
df["desc_norm"] = df.Description.fillna("").map(norm)
df["desc_words"] = df.desc_norm.str.split().str.len()
df["has_name"] = df.Name.notna().astype(int)
df["no_photo"] = (df.PhotoAmt == 0).astype(int)
df["log_desc_words"] = np.log1p(df.desc_words)
for c in ["Age", "Quantity", "Fee"]:
    df["log_" + c] = np.log1p(df[c])
NUM = ["log_Age", "log_Quantity", "log_Fee", "VideoAmt", "PhotoAmt", "has_name", "log_desc_words"]
NUM_SHIP = NUM + ["no_photo"]  # the shipped model only: see section 11.1 for why a 0/1 "no photo" column was added
CAT = ["Type", "Gender", "Vaccinated", "Dewormed", "Sterilized", "State", "Color1", "Color2", "Color3", "Breed1",
       "Breed2", "MaturitySize", "FurLength", "Health"]
MALAY = {"dan", "untuk", "yang", "ini", "sangat", "anak", "kucing", "anjing", "jantan", "betina", "sudah", "boleh",
         "tidak", "dengan", "saya", "comel", "manja", "ada", "nak", "dia"}


def lang(s):
    s = str(s) if isinstance(s, str) else ""
    if not s.strip():
        return "empty"
    if re.search(r"[\u4e00-\u9fff]", s):
        return "chinese"
    return "malay" if len(MALAY & set(norm(s).split())) >= 2 else "english"


df["lang"] = df.Description.map(lang)
# same rule as the appeal builder in section 9: spay/neuter only counts from 4 months of age
df["need"] = ((df.Vaccinated == 2) | (df.Dewormed == 2) | ((df.Sterilized == 2) & (df.Age >= 4)) | (df.Health > 1)).astype(int)


def se_nb(x):  # Nadeau-Bengio corrected SE for 5x5 repeated CV
    return np.std(x, ddof=1) * np.sqrt(1 / len(x) + 1 / (K - 1))


def lr_pipe(num, cat):
    ct = ColumnTransformer([("n", StandardScaler(), num),
                            ("c", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10), cat)])
    return make_pipeline(ct, LogisticRegression(C=1.0, max_iter=3000))


# %% [markdown]
# ## 1. Long-stay model (ML-2): out-of-fold predictions
# Same LR as notebook 01 ("LR full tabular"): the model that ties LightGBM there and is cheap to ship as JSON.

# %%
def oof_lr(y, extra=None, num0=None):
    """Out-of-fold P(y) for every seed; `extra(tr, te) -> (Xtr, Xte)` adds fold-fitted columns; num0 = numeric columns."""
    num0 = NUM if num0 is None else num0
    P, aucs = np.zeros((len(df), len(SEEDS))), []
    for s in SEEDS:
        for k in range(K):
            tr, te = np.where(F[:, s] != k)[0], np.where(F[:, s] == k)[0]
            Xtr, Xte = df.iloc[tr][num0 + CAT].copy(), df.iloc[te][num0 + CAT].copy()
            num = list(num0)
            if extra is not None:
                a, b = extra(tr, te)
                cols = [f"e{i}" for i in range(a.shape[1])]
                Xtr[cols], Xte[cols] = a, b
                num += cols
            m = lr_pipe(num, CAT).fit(Xtr, df[y].values[tr])
            P[te, s] = m.predict_proba(Xte)[:, 1]
            aucs.append(roc_auc_score(df[y].values[te], P[te, s]))
    return P, np.array(aucs)


P4, auc4 = oof_lr("y4")
P30, auc30 = oof_lr("y30")
print(f"LR tab  y4 AUC {auc4.mean():.4f} +- {se_nb(auc4):.4f}   y30 AUC {auc30.mean():.4f} +- {se_nb(auc30):.4f}")
p4 = P4.mean(1)  # seed-averaged out-of-fold prediction, used for calibration, subgroups and policy


# %% [markdown]
# ## 2. Calibration (y4)

# %%
def calib(y, p, bins=10):
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    t = pd.DataFrame({"y": y, "p": p, "bin": q}).groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean"))
    ece = (t.n * (t.mean_pred - t.observed).abs()).sum() / t.n.sum()
    z = np.log(p / (1 - p))
    cal = LogisticRegression(C=1e6).fit(z[:, None], y)
    return t, ece, cal.coef_[0, 0], cal.intercept_[0]


cal_tab, ece4, slope4, icpt4 = calib(df.y4.values, p4)
print(cal_tab.round(3).to_string())
print(f"ECE (deciles) {ece4:.4f}  calibration slope {slope4:.3f}  intercept {icpt4:.3f}")


# %% [markdown]
# ## 3. Where it fails: AUC by subgroup, 95% interval from a bootstrap over duplicate-merged rescuer groups

# %%
def cluster_boot_auc(y, p, g, B=300, seed=0):
    r = np.random.default_rng(seed)
    ug = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in ug}
    out = []
    for _ in range(B):
        take = np.concatenate([idx[k] for k in r.choice(ug, len(ug))])
        if 0 < y[take].mean() < 1:
            out.append(roc_auc_score(y[take], p[take]))
    return np.percentile(out, [2.5, 97.5])


age_b = pd.cut(df.Age, [-1, 3, 12, 36, 1000], labels=["<=3 mo", "4-12 mo", "1-3 y", ">3 y"])
len_b = pd.cut(df.desc_words, [-1, 0, 20, 80, 10000], labels=["0 words", "1-20", "21-80", ">80"])
st = df.State.map(lambda s: {41326: "Selangor", 41401: "Kuala Lumpur", 41327: "Penang", 41336: "Johor", 41330: "Perak"}.get(s, "other states"))
SUBGROUPS = {"species": df.Type.map({1: "dog", 2: "cat"}), "age": age_b.astype(str), "description": len_b.astype(str),
             "language": df.lang, "photos": np.where(df.PhotoAmt == 0, "no photo", "has photo"), "state": st,
             "care need": np.where(df.need == 1, "has unmet need", "no unmet need")}
rows = []
for name, col in SUBGROUPS.items():
    for v in sorted(pd.unique(col)):
        m = (np.asarray(col) == v)
        if m.sum() < 30 or df.y4[m].nunique() < 2:
            rows.append((name, v, int(m.sum()), df.y4[m].mean(), np.nan, np.nan, np.nan))
            continue
        lo, hi = cluster_boot_auc(df.y4.values[m], p4[m], df.group_dup.values[m])
        rows.append((name, v, int(m.sum()), df.y4[m].mean(), roc_auc_score(df.y4[m], p4[m]), lo, hi))
sub = pd.DataFrame(rows, columns=["subgroup", "value", "n", "share_y4", "auc", "lo95", "hi95"])
print(sub.round(3).to_string(index=False))
ART.mkdir(exist_ok=True)
sub.to_csv(ART / "b3_subgroups.csv", index=False)

# %% [markdown]
# ## 4. Do strong embeddings add signal? (paired, same folds)
# Each embedding is reduced to 32 PCA components fitted on the training fold only, then appended to the LR.
# The last row is the shipped model: DINOv2-S plus a 0/1 "no photo" column, added after section 11.1 found listings
# without a photo under-predicted by 27 points.

# %%
abl = []
if (EMB / "images.csv").exists():
    im = pd.read_csv(EMB / "images.csv")
    tx = pd.read_csv(EMB / "texts.csv")
    pos_img = pd.Series(np.arange(len(im)), index=im.key)
    pos_txt = pd.Series(np.arange(len(tx)), index=tx.key)
    has_img = df.PetID.isin(im.key[(im.set == "train_main") & im.ok]).values

    PERM = np.random.default_rng(0).permutation(len(df))

    def emb_rows(name):
        if name.startswith("shuffled:"):  # control: same vectors, assigned to the wrong pets
            return emb_rows(name.split(":", 1)[1])[PERM]
        if name.startswith("img_"):
            A = np.load(EMB / f"{name}.npy").astype(np.float32)
            out = np.zeros((len(df), A.shape[1]), np.float32)
            out[has_img] = A[pos_img[df.PetID[has_img]].values]
            return out
        A = np.load(EMB / f"{name}.npy").astype(np.float32)
        return A[pos_txt[df.PetID].values]

    def pca_extra(*names):
        Ms = [emb_rows(n) for n in names]

        def f(tr, te):
            a, b = [], []
            for M in Ms:
                p = PCA(32, random_state=0).fit(M[tr])
                a.append(p.transform(M[tr]))
                b.append(p.transform(M[te]))
            return np.hstack(a), np.hstack(b)
        return f

    VARIANTS = {"+ image SigLIP2-B": ["img_siglip2_b16"], "+ image DINOv2-S": ["img_dinov2_s"],
                "+ image MobileNetV3-S": ["img_mnv3_s"], "+ text Qwen3-Emb-0.6B": ["txt_qwen3_06b"],
                "+ text e5-small": ["txt_e5_small"], "+ SigLIP2-B + Qwen3": ["img_siglip2_b16", "txt_qwen3_06b"],
                "+ DINOv2-S + e5-small": ["img_dinov2_s", "txt_e5_small"],
                "+ SigLIP2-B shuffled across pets (control)": ["shuffled:img_siglip2_b16"],
                "+ DINOv2-S shuffled across pets (control)": ["shuffled:img_dinov2_s"]}

    # Starter-data features that a live system could not get for free, tested the same way.
    def rj(p):
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    SENT = {p.stem: rj(p) for p in (ADO / "train_sentiment").glob("*.json")}
    META = {p.stem[:-2]: rj(p) for p in (ADO / "train_metadata").glob("*-1.json")}
    ds = lambda p, k: ((SENT.get(p) or {}).get("documentSentiment") or {}).get(k, 0.0)
    first = lambda p, a, b: ((((META.get(p) or {}).get(a) or {}).get(b)) or [{}])[0]
    XG = pd.DataFrame({
        "sent_score": df.PetID.map(lambda p: ds(p, "score")), "sent_mag": np.log1p(df.PetID.map(lambda p: ds(p, "magnitude"))),
        "has_sent": df.PetID.map(lambda p: float(p in SENT)),
        "label1": df.PetID.map(lambda p: ((META.get(p) or {}).get("labelAnnotations") or [{}])[0].get("score", 0.0)),
        "crop_conf": df.PetID.map(lambda p: first(p, "cropHintsAnnotation", "cropHints").get("confidence", 0.0)),
        "crop_imp": df.PetID.map(lambda p: first(p, "cropHintsAnnotation", "cropHints").get("importanceFraction", 0.0)),
        "dom_frac": df.PetID.map(lambda p: ((((META.get(p) or {}).get("imagePropertiesAnnotation") or {}).get("dominantColors") or {}).get("colors") or [{}])[0].get("pixelFraction", 0.0)),
    }).fillna(0).values.astype(np.float32)
    RC = np.log1p(df.groupby("RescuerID").PetID.transform("size").values)[:, None].astype(np.float32)
    RAW = {"+ Google sentiment & photo labels (paid APIs)": XG, "+ rescuer listing count (counts future listings)": RC}
    for y, base in [("y4", auc4), ("y30", auc30)]:
        for v, names in list(VARIANTS.items()) + list(RAW.items()):
            extra = (lambda tr, te, Z=names: (Z[tr], Z[te])) if isinstance(names, np.ndarray) else pca_extra(*names)
            P_, a = oof_lr(y, extra)
            if y == "y4" and v == "+ image DINOv2-S":
                P4img, a_img = P_, a  # the browser already runs DINOv2-S for the duplicate check
            d = a - base
            abl.append(dict(target=y, model="LR tab " + v, auc=a.mean(), delta=d.mean(), se_nb=se_nb(d),
                            folds_better=int((d > 0).sum())))
            print(abl[-1])
    # Shipped model: DINOv2-S plus a 0/1 "no photo" column (section 11.1 found listings without a photo under-predicted).
    P4ship, a_ship = oof_lr("y4", pca_extra("img_dinov2_s"), num0=NUM_SHIP)
    d = a_ship - auc4
    abl.append(dict(target="y4", model="LR tab + image DINOv2-S + no-photo flag (shipped)", auc=a_ship.mean(), delta=d.mean(),
                    se_nb=se_nb(d), folds_better=int((d > 0).sum())))
    d = a_ship - a_img
    print(f"no-photo flag on top of DINOv2-S: AUC {a_img.mean():.4f} -> {a_ship.mean():.4f}, {d.mean():+.4f} +- {se_nb(d):.4f}, "
          f"better in {(d > 0).sum()} of {len(d)} folds")
    abl = pd.DataFrame(abl)
    abl.to_csv(ART / "b3_embedding_ablation.csv", index=False)
    print(abl.round(4).to_string(index=False))

    # Shipped model = LR + DINOv2-S photo + no-photo flag: its calibration and its weakest subgroups
    p4i = P4ship.mean(1)
    _, ece_i, slope_i, icpt_i = calib(df.y4.values, p4i)
    print(f"shipped model: pooled AUC {roc_auc_score(df.y4, p4i):.4f}  ECE {ece_i:.4f}  slope {slope_i:.3f}  intercept {icpt_i:.3f}")
    rows = []
    for name, col in SUBGROUPS.items():
        for v in sorted(pd.unique(col)):
            m = (np.asarray(col) == v)
            if m.sum() >= 30 and df.y4[m].nunique() == 2:
                lo, hi = cluster_boot_auc(df.y4.values[m], p4i[m], df.group_dup.values[m])
                rows.append((name, v, int(m.sum()), roc_auc_score(df.y4[m], p4[m]), roc_auc_score(df.y4[m], p4i[m]), lo, hi))
    sub_i = pd.DataFrame(rows, columns=["subgroup", "value", "n", "auc_tab", "auc_photo", "lo95", "hi95"])
    print(sub_i.round(3).to_string(index=False))
    sub_i.to_csv(ART / "b3_subgroups_photo.csv", index=False)
    pd.DataFrame([{"model": "LR tab", "ece": ece4, "slope": slope4},
                  {"model": "LR tab + DINOv2-S + no-photo flag (shipped)", "ece": ece_i, "slope": slope_i}]).to_csv(ART / "b3_calibration.csv", index=False)
else:
    print("embeddings not found: ablation skipped")

# %% [markdown]
# ## 5. Near-duplicate check (ML-1)
# Question: when a new listing arrives, does its main photo match a listing from a *different* rescuer?
# Operating point fixed in advance: hold at most 1% of honest listings for review. The threshold for each method is
# the 99th percentile of the "null" score, the best match each existing listing has among other rescuers' listings
# (pairs already known as exact duplicates, pHash distance <= 6, are removed from the null). Recall is measured on
# 2,000 sampled listings x 7 synthetic edits, and on a second, different photo of the same pet.

# %%
def bits(h):
    return np.array([int(x, 16) for x in h], dtype=np.uint64)


nd = {}
if (EMB / "images.csv").exists():
    te_df = pd.read_csv(ADO / "test" / "test.csv")
    resc = pd.concat([df[["PetID", "RescuerID"]], te_df[["PetID", "RescuerID"]]]).set_index("PetID").RescuerID
    gidx = im.index[im.set.isin(["train_main", "test_main"]) & im.ok].values
    G = im.loc[gidx].reset_index(drop=True)
    gpos = pd.Series(np.arange(len(G)), index=G.key)
    gR = resc[G.key].values
    qidx = im.index[im.set.isin(["synthetic", "photo2"]) & im.ok].values
    qsrc = gpos.reindex(im.src[qidx]).values
    qidx, qsrc = qidx[~np.isnan(qsrc)], qsrc[~np.isnan(qsrc)].astype(int)
    Q = im.loc[qidx].reset_index(drop=True)
    qlabel = np.where(Q["set"] == "photo2", "photo2", Q["transform"])

    gh = bits(G.phash)
    known = set()  # exact/near-exact duplicate pairs across rescuers (pHash <= 6)
    for s in range(0, len(G), 2048):
        d = np.bitwise_count(gh[s:s + 2048, None] ^ gh[None, :])
        i, j = np.nonzero(d <= 6)
        known |= {(a + s, b) for a, b in zip(i, j) if a + s != b}

    def null_and_recall(score_g, score_q, higher=True):
        """score_g(block_idx) -> block x |G| similarity; score_q -> similarity of each query to its source."""
        null = np.empty(len(G))
        for s in range(0, len(G), 1024):
            S = score_g(np.arange(s, min(s + 1024, len(G)))).astype(np.float32)
            if not higher:
                S = -S
            rows_ = np.arange(s, min(s + 1024, len(G)))
            S[gR[rows_][:, None] == gR[None, :]] = -np.inf  # same rescuer (incl. itself)
            for a, b in known:
                if s <= a < s + 1024:
                    S[a - s, b] = -np.inf
            null[rows_] = S.max(1)
        q = score_q.astype(np.float32) if higher else -score_q.astype(np.float32)  # cast first: uint8 wraps on negation
        return null, q, pick_thr(null)

    def pick_thr(null, rate=0.01):
        """Lowest threshold that holds at most `rate` of honest listings (handles ties in integer pHash distances)."""
        s = np.sort(null)
        vals = np.unique(s)
        held = 1 - np.searchsorted(s, vals, side="left") / len(s)
        return vals[held <= rate].min()

    def pct(x, null):
        s = np.sort(null)
        return np.searchsorted(s, x, side="right") / len(s)

    methods = {"pHash (rule)": None, "MobileNetV3-S": "img_mnv3_s", "DINOv2-S": "img_dinov2_s",
               "DINOv2-B": "img_dinov2_b", "SigLIP2-B": "img_siglip2_b16", "pHash or DINOv2-S": "combo"}
    qh = bits(Q.phash)
    res, hits = [], {}
    for name, f in methods.items():
        if f is None:
            null, q, thr = null_and_recall(lambda r: np.bitwise_count(gh[r, None] ^ gh[None, :]),
                                           np.bitwise_count(qh ^ gh[qsrc]), higher=False)
        elif f == "combo":  # each score turned into its percentile among honest listings, then the larger one is used
            a, b = nd["pHash (rule)"], nd["DINOv2-S"]
            null = np.maximum(pct(a["null"], a["null"]), pct(b["null"], b["null"]))
            q = np.maximum(pct(a["q"], a["null"]), pct(b["q"], b["null"]))
            thr = pick_thr(null)
        else:
            A = np.load(EMB / f"{f}.npy").astype(np.float32)
            GA, QA = A[gidx], A[qidx]
            null, q, thr = null_and_recall(lambda r: GA[r] @ GA.T, (QA * GA[qsrc]).sum(1))
        held = (null >= thr).mean()
        h = q >= thr
        hits[name] = h
        for lab in ["crop", "rotate", "flip", "jpeg", "screenshot", "color", "combo", "photo2"]:
            m = qlabel == lab
            res.append(dict(method=name, edit=lab, n=int(m.sum()), recall=h[m].mean(), hold_rate=held, thr=thr))
        nd[name] = dict(null=null, q=q, thr=thr)
    nd_tab = pd.DataFrame(res)
    piv = nd_tab.pivot(index="edit", columns="method", values="recall")[list(methods)]
    syn = qlabel != "photo2"
    piv.loc["all 7 edits"] = [hits[m][syn].mean() for m in methods]
    piv.loc["hold rate (honest listings)"] = [nd_tab[nd_tab.method == m].hold_rate.iloc[0] for m in methods]
    print(piv.round(3).to_string())
    for m in methods:
        if m != "pHash (rule)":
            d = hits[m][syn].astype(float) - hits["pHash (rule)"][syn]
            print(f"{m} - pHash recall on 7 edits: {d.mean():+.3f} +- {d.std(ddof=1) / np.sqrt(len(d)):.3f} (SE, n={len(d)})")
    piv.to_csv(ART / "b5_near_dup_recall.csv")

# %% [markdown]
# ### 5b. Same check for descriptions (at least 10 words)
# Gallery: every Adoption description with >= 10 words. Null: best match among other rescuers' descriptions, with
# word-for-word identical texts removed. Queries: 2,000 descriptions x 3 edits (first 60% only, sentences shuffled,
# name and numbers changed).

# %%
if (EMB / "texts.csv").exists():
    syn_t = pd.read_csv(EMB / "texts_synthetic.csv")
    allt = pd.concat([df[["PetID", "Description", "RescuerID"]], te_df[["PetID", "Description", "RescuerID"]]])
    allt["norm"] = allt.Description.fillna("").map(norm)
    keep = (allt.norm.str.split().str.len() >= 10).values
    T = allt[keep].reset_index(drop=True)
    tpos_all = pd.Series(np.arange(len(tx)), index=tx.key)
    tposG = pd.Series(np.arange(len(T)), index=T.PetID)
    syn_t = syn_t[syn_t.src.isin(T.PetID)].reset_index(drop=True)
    qs = tposG[syn_t.src].values
    TR = T.RescuerID.values
    same_text = pd.factorize(T.norm)[0]

    tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, dtype=np.float32)
    TG = tf.fit_transform(T.norm)
    TQ = tf.transform(syn_t.text.map(norm))
    vecs = {"char TF-IDF (classical)": (TG, TQ)}
    for nm, f in [("e5-small", "txt_e5_small"), ("Qwen3-Emb-0.6B", "txt_qwen3_06b")]:
        A = np.load(EMB / f"{f}.npy").astype(np.float32)
        vecs[nm] = (A[tpos_all[T.PetID].values], A[tpos_all[syn_t.key].values])
    trows = []
    for nm, (VG, VQ) in vecs.items():
        null = np.empty(len(T))
        for s in range(0, len(T), 1024):
            r = np.arange(s, min(s + 1024, len(T)))
            S = VG[r] @ VG.T
            S = S.toarray() if hasattr(S, "toarray") else S
            S[(TR[r][:, None] == TR[None, :]) | (same_text[r][:, None] == same_text[None, :])] = -np.inf
            null[r] = S.max(1)
        thr = np.quantile(null, 0.99)
        q = VQ.multiply(VG[qs]).sum(1).A1 if hasattr(VQ, "multiply") else (VQ * VG[qs]).sum(1)
        for e in ["trunc60", "shuffle", "rename"]:
            m = (syn_t["transform"] == e).values
            trows.append(dict(method=nm, edit=e, n=int(m.sum()), recall=(q[m] >= thr).mean(), thr=thr, hold_rate=(null >= thr).mean()))
    ttab = pd.DataFrame(trows).pivot(index="edit", columns="method", values="recall")
    print(ttab.round(3).to_string())
    ttab.to_csv(ART / "b5_text_near_dup_recall.csv")

# %% [markdown]
# ## 6. Match-fund policy: which pets get the sponsor's match badge?
# Each month the sponsor can match gifts for 10% of listed pets. Goal: the match should reach pets that would
# otherwise wait longest (class 4: not adopted after 100 days). Harm measured at the same time: how concentrated the
# badges are on a few rescuers. Evaluated inside each test fold (25 folds), paired against the same fold.
# The shipped rule picks among pets with an unmet care need and a photo (a badge needs a photo the copy check can run
# on), at most 3 per rescuer; its fair comparison is random picks from that same pool.

# %%
def pick_top(score, n, resc, cap=None):
    order = np.argsort(-score, kind="stable")
    if cap is None:
        return order[:n]
    out, cnt = [], {}
    for i in order:
        if cnt.get(resc[i], 0) < cap:
            out.append(i)
            cnt[resc[i]] = cnt.get(resc[i], 0) + 1
            if len(out) == n:
                break
    return np.array(out)


POL = ["random", "oldest pet first", "unmet care need, random", "model", "model, max 3 per rescuer",
       "model within unmet need, max 3 per rescuer"]
if "P4img" in globals():
    POL += ["model + photo (DINOv2-S), max 3 per rescuer", "model + photo within unmet need, max 3 per rescuer",
            "unmet care need and a photo, random", "shipped: model + photo + no-photo flag, unmet need and a photo, max 3 per rescuer"]
recs = []
for s in SEEDS:
    for k in range(K):
        te = np.where(F[:, s] == k)[0]
        y, p, r_, age, need = df.y4.values[te], P4[te, s], df.RescuerID.values[te], df.Age.values[te], df.need.values[te]
        ok = (need == 1) & (df.PhotoAmt.values[te] > 0)  # a badge needs a photo: only then can the copy check run on it
        n = int(round(0.10 * len(te)))
        rr = np.random.default_rng(1000 * s + k)
        for pol in POL:
            draws = 100 if "random" in pol else 1
            for _ in range(draws):
                if pol == "random":
                    c = rr.choice(len(te), n, replace=False)
                elif pol == "oldest pet first":
                    c = pick_top(age + rr.random(len(te)) * 1e-3, n, r_)
                elif pol == "unmet care need, random":
                    c = rr.choice(np.where(need == 1)[0], n, replace=False)
                elif pol == "unmet care need and a photo, random":
                    c = rr.choice(np.where(ok)[0], n, replace=False)
                elif pol.startswith("shipped"):
                    c = pick_top(np.where(ok, P4ship[te, s], -1), n, r_, cap=3)
                elif pol == "model":
                    c = pick_top(p, n, r_)
                elif pol == "model, max 3 per rescuer":
                    c = pick_top(p, n, r_, cap=3)
                elif pol == "model + photo within unmet need, max 3 per rescuer":  # what the product can run: only pets with an appeal
                    c = pick_top(np.where(need == 1, P4img[te, s], -1), n, r_, cap=3)
                elif pol.startswith("model + photo"):
                    c = pick_top(P4img[te, s], n, r_, cap=3)
                else:
                    c = pick_top(np.where(need == 1, p, -1), n, r_, cap=3)
                vc = pd.Series(r_[c]).value_counts()
                recs.append(dict(policy=pol, seed=s, fold=k, hit=y[c].mean(), need=need[c].mean(),
                                 rescuers=len(vc), top_rescuer_share=vc.iloc[0] / n))
pol = pd.DataFrame(recs).groupby(["policy", "seed", "fold"]).mean().reset_index()
summ = pol.groupby("policy")[["hit", "need", "rescuers", "top_rescuer_share"]].mean().loc[POL]
base = pol[pol.policy == "random"].set_index(["seed", "fold"]).hit
summ["delta_hit_vs_random"] = [(pol[pol.policy == q].set_index(["seed", "fold"]).hit - base).mean() for q in POL]
summ["se_nb"] = [se_nb((pol[pol.policy == q].set_index(["seed", "fold"]).hit - base).values) for q in POL]
print(f"prevalence of class 4: {df.y4.mean():.3f}")
print(summ.round(3).to_string())
summ.to_csv(ART / "b4_policy.csv")

# %% [markdown]
# ## 7. Money and cost per 1,000 monthly active users
# cash in month = MAU x r x [(1 - m) x g + m x s]. Every input is an assumption with its basis in
# `research/fundraising-cost-benchmarks.md` section 4 (M+R Benchmarks 2026 animal-welfare figures, scaled to Malaysia).
# Fees: Stripe Malaysia 3% + RM1 per payment (default, the most expensive rail); DuitNow QR 1.2% shown for comparison.
# Hosting: Cloudflare free tier (RM0), or the $5/month paid plan = RM20.81 at 4.1615 MYR/USD. Inference runs in the
# browser (RM0). The host said staffing costs need not be counted (Discussion, 2026-12-20), so review time is a
# sensitivity column only: 20 appeals x 5 min + 15% held x 10 min at the minimum wage of RM8.72/h (P.U.(A) 376/2024).

# %%
SCEN = {"low": (0.005, 15, 0.05, 10), "base": (0.010, 30, 0.10, 20), "high": (0.0128, 60, 0.15, 30), "zero": (0, 30, 0.1, 20)}
review = (20 * 5 + 0.15 * 20 * 10) / 60 * 8.72
paid_hosting = 5 * 4.1615
money = []
for k, (r, g, m, s) in SCEN.items():
    donors = 1000 * r
    cash = donors * ((1 - m) * g + m * s)
    fee = 0.03 * cash + 1.0 * donors
    money.append(dict(scenario=k, donors=donors, cash_in=cash, card_fees=fee, duitnow_fees=0.012 * cash, hosting=0.0,
                      inference=0.0, net_to_care=cash - fee, net_paid_hosting=cash - fee - paid_hosting,
                      review_labour_sensitivity=review, net_if_review_paid=cash - fee - review))
money = pd.DataFrame(money).set_index("scenario")
print(money.round(1).to_string())
money.to_csv(ART / "b2_money.csv")
assert abs(money.loc["base", "cash_in"] - 290) < 1e-9

# %% [markdown]
# ## 8. Export the shipped long-stay model to JSON and check the browser formula matches sklearn

# %%
final = lr_pipe(NUM, CAT).fit(df[NUM + CAT], df.y4)
ct, lr = final.named_steps["columntransformer"], final.named_steps["logisticregression"]
sc, oh = ct.named_transformers_["n"], ct.named_transformers_["c"]
coef = lr.coef_[0]
w_num, w_cat = coef[:len(NUM)], coef[len(NUM):]
spec = {"target": "P(not adopted within 100 days)", "intercept": float(lr.intercept_[0]),
        "numeric": {c: {"mean": float(mu), "scale": float(sd), "w": float(w)} for c, mu, sd, w in zip(NUM, sc.mean_, sc.scale_, w_num)},
        "categorical": {}, "preprocess": "log_X = ln(1+X); desc_words = tokens after lowercasing and replacing non-word characters with spaces"}
pos = 0
for c, cats, inf in zip(CAT, oh.categories_, oh.infrequent_categories_):
    inf = set() if inf is None else set(inf.tolist())
    kept = [v for v in cats if v not in inf]
    d = {str(int(v)): float(w_cat[pos + i]) for i, v in enumerate(kept)}
    pos += len(kept)
    if inf:
        d["__other__"] = float(w_cat[pos])
        pos += 1
    spec["categorical"][c] = d
assert pos == len(w_cat)


def score_json(row, sp):
    z = sp["intercept"] + sum((row[c] - v["mean"]) / v["scale"] * v["w"] for c, v in sp["numeric"].items())
    for c, d in sp["categorical"].items():
        z += d.get(str(int(row[c])), d.get("__other__", 0.0))
    return 1 / (1 + np.exp(-z))


chk = df.sample(500, random_state=0)
diff = np.abs(np.array([score_json(r, spec) for _, r in chk.iterrows()]) - final.predict_proba(chk[NUM + CAT])[:, 1]).max()
print(f"JSON vs sklearn max abs diff on 500 rows: {diff:.2e}")
assert diff < 1e-9
blob = json.dumps(spec, sort_keys=True).encode()
(ART / "model_ml2_y4.json").write_bytes(blob)
print(f"model_ml2_y4.json {len(blob) / 1024:.1f} KB sha256 {hashlib.sha256(blob).hexdigest()[:16]}")

# %% [markdown]
# ## 9. Appeals built from profile flags x sourced prices
# One line item per unmet need: vaccine if `Vaccinated` = No (one dose), deworming if `Dewormed` = No,
# spay/neuter if `Sterilized` = No and the pet is at least 4 months old, a vet check if `Health` is not "healthy".
# Default prices are the SPCA Selangor / SPAC Shah Alam list prices; caps are the typical private-clinic prices
# (`research/vet-prices-and-licenses.md`). Group listings (`Quantity` > 1) are multiplied by the number of pets.

# %%
PRICE = {"vaccine": {1: (60, 100), 2: (50, 80)}, "deworm": {1: (5, 20), 2: (5, 20)}, "check": {1: (30, 80), 2: (30, 80)}}
SPAY = {(1, 1): (180, 300), (1, 2): (180, 300), (2, 1): (120, 150), (2, 2): (120, 200)}  # (species, sex): dog=1, cat=2; male=1, female=2


def appeal(r, col=0):
    items = {}
    if r.Vaccinated == 2:
        items["vaccine"] = PRICE["vaccine"][r.Type][col]
    if r.Dewormed == 2:
        items["deworm"] = PRICE["deworm"][r.Type][col]
    if r.Sterilized == 2 and r.Age >= 4:
        items["spay/neuter"] = SPAY[(r.Type, r.Gender if r.Gender in (1, 2) else 2)][col]
    if r.Health > 1:
        items["vet check"] = PRICE["check"][r.Type][col]
    return items


ap = df.apply(lambda r: sum(appeal(r).values()) * r.Quantity, axis=1)
cap = df.apply(lambda r: sum(appeal(r, 1).values()) * r.Quantity, axis=1)
has = ap > 0
assert (has.values == df.need.astype(bool).values).all()  # appeal rule and policy "need" are the same rule
print(f"listings with at least one fundable item: {has.mean():.1%} ({has.sum()} of {len(df)})")
print(f"appeal at default prices: median RM{ap[has].median():.0f}, p90 RM{ap[has].quantile(0.9):.0f}; at caps: median RM{cap[has].median():.0f}")
print(f"total unmet basic care in the starter data: RM{ap.sum():,.0f} at default prices, RM{cap.sum():,.0f} at caps")
items = pd.Series([k for _, r in df.iterrows() for k in appeal(r)]).value_counts()
print(items.to_string())
pd.DataFrame({"share_with_item": [has.mean()], "median_default": [ap[has].median()], "p90_default": [ap[has].quantile(0.9)],
              "median_cap": [cap[has].median()], "total_default": [ap.sum()], "total_cap": [cap.sum()]}).to_csv(ART / "b2_appeals.csv", index=False)

# %% [markdown]
# ## 10. Export the shipped model (LR + 32 PCA components of the DINOv2-small photo vector + a "no photo" column)
# The browser computes the same DINOv2-small vector it already needs for the duplicate check (224x224 resize, no crop,
# ImageNet normalisation, CLS output, L2-normalised), projects it with the PCA below, then applies the LR.

# %%
if "P4img" in globals():
    Mimg = emb_rows("img_dinov2_s")
    pca = PCA(32, random_state=0).fit(Mimg)
    cols = [f"e{i}" for i in range(32)]
    Xall = df[NUM_SHIP + CAT].copy()
    Xall[cols] = pca.transform(Mimg)
    final2 = lr_pipe(NUM_SHIP + cols, CAT).fit(Xall, df.y4)
    ct2, lr2 = final2.named_steps["columntransformer"], final2.named_steps["logisticregression"]
    sc2, oh2 = ct2.named_transformers_["n"], ct2.named_transformers_["c"]
    c2 = lr2.coef_[0]
    nn = len(NUM_SHIP) + 32
    spec2 = {"target": spec["target"], "intercept": float(lr2.intercept_[0]), "preprocess": spec["preprocess"] + "; no_photo = 1 if PhotoAmt is 0",
             "image": {"model": "facebook/dinov2-small", "input": "224x224 RGB, no crop, ImageNet mean/std, CLS, L2-normalised",
                       "pca_mean": pca.mean_.round(7).tolist(), "pca_components": pca.components_.round(7).tolist()},
             "numeric": {c: {"mean": float(mu), "scale": float(sd), "w": float(w)} for c, mu, sd, w in zip(NUM_SHIP + cols, sc2.mean_, sc2.scale_, c2[:nn])},
             "categorical": {}}
    pos = nn
    for c, cats, inf in zip(CAT, oh2.categories_, oh2.infrequent_categories_):
        inf = set() if inf is None else set(inf.tolist())
        kept = [v for v in cats if v not in inf]
        d = {str(int(v)): float(c2[pos + i]) for i, v in enumerate(kept)}
        pos += len(kept)
        if inf:
            d["__other__"] = float(c2[pos])
            pos += 1
        spec2["categorical"][c] = d
    assert pos == len(c2)
    ii = chk.index.values
    E = (Mimg[ii] - np.array(spec2["image"]["pca_mean"])) @ np.array(spec2["image"]["pca_components"]).T
    chk2 = chk.copy()
    chk2[cols] = E
    diff2 = np.abs(np.array([score_json(r, spec2) for _, r in chk2.iterrows()]) - final2.predict_proba(Xall.loc[ii])[:, 1]).max()
    print(f"photo model: JSON vs sklearn max abs diff {diff2:.2e}")
    assert diff2 < 1e-5  # PCA weights rounded to 7 decimals
    blob2 = json.dumps(spec2, sort_keys=True).encode()
    (ART / "model_ml2_y4_photo.json").write_bytes(blob2)
    print(f"model_ml2_y4_photo.json {len(blob2) / 1024:.0f} KB sha256 {hashlib.sha256(blob2).hexdigest()[:16]}")

# %% [markdown]
# ## 11. Where it fails (B10)
# Everything reuses out-of-fold predictions from section 4, the badge rules from section 6 and the hand-labelled copy
# pairs. The shipped waiting-time model is LR + DINOv2-S photo vector + a 0/1 "no photo" column; the column was added
# because of what 11.1 found in the model without it (LR + DINOv2-S), so 11.1 shows both. The shipped badge rule picks
# among pets with an unmet care need and a photo, at most 3 per rescuer.
#
# ### 11.1 Calibration by group
# The badge goes to pets above a fixed probability, so a group whose risk is under-predicted gets fewer badges than it
# should. Gap = observed minus predicted share of pets still waiting after 100 days, in percentage points, before and
# after the "no photo" column, with a 95% interval (shipped model) from resampling duplicate-merged rescuer groups.

# %%
def boot_gap(y, p, g, B=300, seed=0):
    r = np.random.default_rng(seed)
    _, inv = np.unique(g, return_inverse=True)
    sy, sp, n = np.bincount(inv, y), np.bincount(inv, p), np.bincount(inv)
    w = np.stack([np.bincount(r.integers(0, len(n), len(n)), minlength=len(n)) for _ in range(B)])
    return np.percentile((w @ sy - w @ sp) / (w @ n), [2.5, 97.5])


if "P4img" in globals():
    p4i_noflag, p4i = P4img.mean(1), P4ship.mean(1)
    yv, gv, needv, photov = df.y4.values, df.group_dup.values, df.need.values, df.PhotoAmt.values > 0
    rows = []
    for name, col in SUBGROUPS.items():
        for v in sorted(pd.unique(col)):
            m = np.asarray(col) == v
            lo, hi = boot_gap(yv[m], p4i[m], gv[m])
            rows.append(dict(subgroup=name, value=v, n=int(m.sum()), observed=yv[m].mean(),
                             gap_form_only_pp=100 * (yv[m].mean() - P4.mean(1)[m].mean()), predicted_no_flag=p4i_noflag[m].mean(),
                             gap_no_flag_pp=100 * (yv[m].mean() - p4i_noflag[m].mean()), predicted=p4i[m].mean(),
                             gap_pp=100 * (yv[m].mean() - p4i[m].mean()), lo95_pp=100 * lo, hi95_pp=100 * hi))
    calg = pd.DataFrame(rows)
    print(calg.round(3).to_string(index=False))
    calg.to_csv(ART / "b10_calibration_by_group.csv", index=False)

# %% [markdown]
# **What it shows.** For most groups the predicted share is within a few points of the observed one. Without the
# "no photo" column, the clear failure was listings with no photo: 62% of them still wait after 100 days, but the model
# predicted 35%, a gap of 27 points. The form-only model had the same gap (28 points), so the photo vector was not the
# cause: the photo count enters the model as a straight line, and having no photo at all is a jump a straight line
# cannot draw. With the column the gap closes (under 0.1 point, interval -5.7 to +4.9), AUC rises by 0.008 (section 4,
# better in all 25 folds), and no other group's gap grows by more than 0.3 point. What remains: pets over 3 years are over-predicted by about 5
# points and pets aged 4 to 12 months under-predicted by about 3. Chinese descriptions show +12 points, but there are
# only 143 and the interval crosses zero.

# %% [markdown]
# ### 11.2 Who the badge reaches, and who it misses
# For each of the 25 test folds, the shipped rule badges 10% of listings. Per group: its share of all badges, its share
# of the pets the badge is meant for (unmet care need and still waiting after 100 days), the share of the group's badges
# that reach such a pet, and the share of such pets that get a badge. A group whose badge share is far below its share
# of long waiters is under-served. Pets with no unmet need cannot get a badge at all, since they have no appeal, and
# pets without a photo are left out on purpose, since the copy check cannot run on them.

# %%
if "P4img" in globals():
    acc, lw = {}, yv == 1
    for s in SEEDS:
        for k in range(K):
            te = np.where(F[:, s] == k)[0]
            c = te[pick_top(np.where((needv[te] == 1) & photov[te], P4ship[te, s], -1), int(round(0.10 * len(te))), df.RescuerID.values[te], cap=3)]
            b, t = np.zeros(len(df), bool), np.zeros(len(df), bool)
            b[c], t[te] = True, True
            for name, col in SUBGROUPS.items():
                if name == "care need":
                    continue
                col = np.asarray(col)
                for v in np.unique(col):
                    m = t & (col == v)
                    acc[(name, v)] = acc.get((name, v), 0) + np.array([(b & m).sum(), (b & m & lw).sum(), (m & (needv == 1) & lw).sum()])
    reach = pd.DataFrame([dict(subgroup=a, value=v, badges=x[0], badges_reaching_long_waiters=x[1], long_waiters_with_need=x[2])
                          for (a, v), x in acc.items()])
    tot = reach.groupby("subgroup")[["badges", "long_waiters_with_need", "badges_reaching_long_waiters"]].transform("sum")
    reach["badge_share"] = reach.badges / tot.badges
    reach["long_waiter_share"] = reach.long_waiters_with_need / tot.long_waiters_with_need
    reach["hit_rate"] = reach.badges_reaching_long_waiters / reach.badges.where(reach.badges > 0)
    reach["coverage"] = reach.badges_reaching_long_waiters / reach.long_waiters_with_need.where(reach.long_waiters_with_need > 0)
    reach["long_waiters_per_seed"] = reach.long_waiters_with_need / len(SEEDS)  # each pet is in one test fold per seed
    print(reach.drop(columns=["badges", "badges_reaching_long_waiters", "long_waiters_with_need"]).round(3).to_string(index=False))
    print(f"long waiters with no unmet care need, so no appeal and no badge: {(lw & (needv == 0)).sum()} of {lw.sum()} "
          f"({(lw & (needv == 0)).mean() / lw.mean():.1%}); with an unmet need but no photo, left out by the photo rule: "
          f"{(lw & (needv == 1) & ~photov).sum()}")
    reach.to_csv(ART / "b10_badge_reach_by_group.csv", index=False)

# %% [markdown]
# **What it shows.** The badge under-serves the youngest pets. Pets up to 3 months old are 42% of the long waiters the
# badge is meant for but get 26% of the badges, and only 20% of them are badged, against 62% of pets aged 1 to 3 years.
# Most young pets are adopted quickly, so the model ranks the young ones who do wait low. Cats get 44% of badges against
# 49% of long waiters, and Selangor 47% against 52%. Pets without a photo (6% of these long waiters) get none, by
# design; section 6 shows the cost, 56% of badges reaching long waiters against 59% for the same kind of rule without
# the photo requirement. Separately, 45% of all long waiters have no unmet care need, so they never have an appeal and
# can never be badged: the hit rate in section 6 is measured among pets with an appeal only.

# %% [markdown]
# ### 11.3 Confident mistakes of the waiting-time model
# The listings the model is most sure about and gets wrong: the top tenth of predicted risk that was adopted within a
# week (AdoptionSpeed 0 or 1), and the bottom tenth that still waited after 100 days. Compared with all listings on
# what the form records. Then a floor on what any model of this form can do: same-rescuer listings with the same
# description (usually littermates posted one by one) whose outcomes still differ.

# %%
if "P4img" in globals():
    dec = pd.qcut(p4i, 10, labels=False)
    fast, slow = df.AdoptionSpeed.values <= 1, yv == 1
    print("mean predicted risk by true AdoptionSpeed class:", pd.Series(p4i).groupby(df.AdoptionSpeed.values).mean().round(3).to_dict())
    sets = {"all listings": np.ones(len(df), bool), "top tenth": dec == 9, "top tenth, adopted within a week": (dec == 9) & fast,
            "bottom tenth": dec == 0, "bottom tenth, waited 100+ days": (dec == 0) & slow}
    prof = pd.DataFrame({k: {"n": m.sum(), "median age (months)": df.Age[m].median(), "dogs": (df.Type[m] == 1).mean(),
                             "median photos": df.PhotoAmt[m].median(), "no photo": (df.PhotoAmt[m] == 0).mean(),
                             "median description words": df.desc_words[m].median(), "Malay or Chinese text": df.lang[m].isin(["malay", "chinese"]).mean(),
                             "more than one pet in listing": (df.Quantity[m] > 1).mean(), "adoption fee above 0": (df.Fee[m] > 0).mean(),
                             "mixed or domestic breed": df.Breed1[m].isin([307, 264, 265, 266, 299]).mean(), "unmet care need": needv[m].mean(),
                             "still waiting after 100 days": yv[m].mean()} for k, m in sets.items()})
    print(prof.round(3).to_string())
    prof.to_csv(ART / "b10_confident_errors.csv")
    sib = df[df.desc_words >= 10].groupby(["RescuerID", "desc_norm"]).y4.agg(["size", "nunique"])
    sib = sib[sib["size"] >= 2]
    print(f"same-rescuer sets with an identical description (10+ words): {len(sib)} sets, {sib['size'].sum()} listings; "
          f"outcome (100+ days or not) differs within {(sib['nunique'] > 1).mean():.0%} of the sets")

# %% [markdown]
# **What it shows.** The model separates pets that wait over 100 days (mean prediction 0.43) from the rest, but barely
# orders the faster classes (0.21, 0.19, 0.23 and 0.26 for classes 0 to 3), so it should not be read as a waiting-time
# estimate below the 100-day line. Its confident mistakes are few and have a profile: 98 of the top tenth (7%) were
# adopted within a week; against the whole top tenth they are more often cats (55% against 29%) and listings of several
# pets (37% against 30%). 72 of the bottom tenth (5%) waited over 100 days; against the whole bottom tenth they are more
# often written in Malay or Chinese (10% against 3%) and listings of several pets (25% against 15%). Listings from one rescuer with an identical description, mostly littermates,
# share their outcome in 93% of 263 sets.

# %% [markdown]
# ### 11.4 Copy check: what the false alarms look like, and what the checks never see
# Hand-labelled flagged pairs from different rescuers (part 4 in the combined notebook; `artifacts/label/pairs.csv`
# locally). A "hub" is a photo flagged against three or more other listings.

# %%
lab = pairs if "pairs" in globals() and "label" in getattr(pairs, "columns", []) else pd.read_csv(ART / "label" / "pairs.csv")
lab = lab.assign(kind=np.select([lab.label.str.startswith("same"), lab.label == "different animal"], ["real copy", "different animal"], "unsure"))
deg = pd.concat([lab.a_pet, lab.b_pet]).value_counts()
lab["both under 4 months"] = (lab.a_Age <= 3) & (lab.b_Age <= 3)
lab["same species and breed"] = (lab.a_Type == lab.b_Type) & (lab.a_Breed1 == lab.b_Breed1)
lab["same name"] = lab.a_Name.fillna("").str.strip().str.lower().eq(lab.b_Name.fillna("").str.strip().str.lower()) & lab.a_Name.notna()
lab["involves a hub photo"] = (lab.a_pet.map(deg) >= 3) | (lab.b_pet.map(deg) >= 3)
fp = lab.groupby(["bucket", "kind"]).agg(pairs=("kind", "size"), **{c: (c, "mean") for c in
          ["both under 4 months", "same species and breed", "same name", "involves a hub photo"]})
print(fp.round(2).to_string())
fp.to_csv(ART / "b10_copy_check_pairs.csv")
print("most-flagged photos:", deg.head(5).to_dict())

allx = pd.concat([pd.read_csv(ADO / "train" / "train.csv"), pd.read_csv(ADO / "test" / "test.csv")])
words = allx.Description.fillna("").map(norm).str.split().str.len()
zh = allx.Description.fillna("").str.contains(r"[\u4e00-\u9fff]")
print(f"never photo-checked (no photo): {(allx.PhotoAmt == 0).mean():.1%} of {len(allx)} listings; "
      f"never text-checked (under 10 words): {(words < 10).mean():.1%}; "
      f"Chinese descriptions under 10 'words' (no spaces between words): {(words[zh] < 10).mean():.0%} of {zh.sum()}")

# %% [markdown]
# **What it shows.** The photo model's false alarms are a different kind of error from pHash's. Of the pairs only
# DINOv2-S flagged that were different animals, 90% are two pets under 4 months, 91% share species and breed, and 76%
# involve a hub photo, against 6% of the real copies DINOv2-S found. The two most-flagged photos are both tan
# mixed-breed puppies held up in a hand. Ignoring matches to hub photos would remove most of these false alarms, but it is not
# shipped: it would be a rule tuned on the same 255 labelled pairs, and needs a fresh labelled set to test. pHash's false
# alarms are rarely young or same-breed (23% and 24%). The photo check never sees the 2.4% of listings without a photo,
# and the text check skips the 11.2% of descriptions under 10 words.

# %% [markdown]
# ### 11.5 What did not work, in one place
# Each line is measured elsewhere in this notebook; the numbers are read back from the saved tables.

# %%
b1 = pd.read_csv(ART / "b1_fold_metrics.csv")
auc = lambda t, sch, m: b1[(b1.target == t) & (b1.scheme == sch) & (b1.model == m)].sort_values(["seed", "fold"]).auc.values
d_lgbm = auc("y4", "dup", "lgbm_tab_tfidf") - auc("y4", "dup", "lr_tab")
neg = [("Decision trees (LightGBM) + description words instead of logistic regression", f"AUC {d_lgbm.mean():+.3f} ± {se_nb(d_lgbm):.3f}", "not shipped"),
       ("Random folds instead of rescuer-grouped folds (same LightGBM)", f"AUC {auc('y4', 'random', 'lgbm_tab_tfidf').mean():.3f} vs {auc('y4', 'dup', 'lgbm_tab_tfidf').mean():.3f}", "leak, not used")]
ab = pd.read_csv(ART / "b3_embedding_ablation.csv").query("target == 'y4'").set_index("model")
for m, why in [("LR tab + text Qwen3-Emb-0.6B", "gain too small for its download"), ("LR tab + text e5-small", "not shipped"),
               ("LR tab + DINOv2-S shuffled across pets (control)", "control: no gain, as it should be"),
               ("LR tab + Google sentiment & photo labels (paid APIs)", "paid API per listing"),
               ("LR tab + rescuer listing count (counts future listings)", "uses the future, not shipped")]:
    if m in ab.index:
        neg.append((m.replace("LR tab + ", "Add "), f"AUC {ab.delta[m]:+.3f} ± {ab.se_nb[m]:.3f}", why))
tt = pd.read_csv(ART / "b5_text_near_dup_recall.csv", index_col=0)
neg.append(("Neural text models for copied descriptions (rename edit)", f"recall {tt.loc['rename', 'Qwen3-Emb-0.6B']:.2f} (Qwen3), "
            f"{tt.loc['rename', 'e5-small']:.2f} (e5) vs {tt.loc['rename', 'char TF-IDF (classical)']:.2f} (letter sequences)", "not shipped"))
pr = pd.read_csv(ART / "b5_near_dup_recall.csv", index_col=0)
neg.append(("Copy check on a different photo of the same pet", f"recall {pr.loc['photo2', 'pHash or DINOv2-S']:.2f} (shipped), {pr.loc['photo2', 'SigLIP2-B']:.2f} (SigLIP 2)", "open weakness"))
neg = pd.DataFrame(neg, columns=["idea", "measured", "decision"])
print(neg.to_string(index=False))
neg.to_csv(ART / "b10_negative_results.csv", index=False)

# %% [markdown]
# ## 12. Premium test: can a paying sponsor aim its match at one state and species?
# Written before the run. A paying sponsor, such as a vet chain in Selangor, could pick a segment like "cats in
# Selangor" and have its own match pool go to pets there; the free pool stays national. The model is worth selling for a
# segment only if it beats what the sponsor could do without it.
# - Segments: state x species, for the five named states of section 3, with at least 300 pets in the training data that
#   could hold a badge (an unmet care need and a photo). Smaller segments are not offered, so a sponsor cannot aim at a
#   rescuer it knows.
# - In each of the 25 test folds the sponsor badges the same share of the segment's eligible pets as the shipped rule
#   badges nationally. Every rule uses the same pets and at most 3 per rescuer; only the ranking differs: the shipped
#   model, oldest pet first, or random (100 draws). Score: share of badges reaching pets still waiting after 100 days.
#   Added after the first run stopped on a check, before any number was seen: where the 3-per-rescuer cap leaves fewer
#   pets than that share (one fold for dogs in Penang, 30 against 31), every rule badges only as many as the cap allows.
# - Gate: a segment is offered only if model minus random is at least 2 standard errors (Nadeau-Bengio).
# - Harm: a badge moved from the national pool into the segment reaches a long waiter with a different chance;
#   reported as segment model minus the shipped national rule, in the same fold.

# %%
if "P4ship" in globals():
    spec, stv = df.Type.map({1: "dog", 2: "cat"}).values, st.values
    elig = (df.need.values == 1) & (df.PhotoAmt.values > 0)
    segs = [(a, b) for a in ["Selangor", "Kuala Lumpur", "Penang", "Johor", "Perak"] for b in ("dog", "cat")
            if (elig & (stv == a) & (spec == b)).sum() >= 300]
    recs = []
    for s in SEEDS:
        for k in range(K):
            te = np.where(F[:, s] == k)[0]
            y, r_, age, sc, ok = df.y4.values[te], df.RescuerID.values[te], df.Age.values[te], P4ship[te, s], elig[te]
            n = int(round(0.10 * len(te)))
            nat = pick_top(np.where(ok, sc, -1), n, r_, cap=3)
            share = n / ok.sum()
            rr = np.random.default_rng(5000 + 1000 * s + k)
            for a, b in segs:
                m = ok & (stv[te] == a) & (spec[te] == b)
                room = pd.Series(r_[m]).value_counts().clip(upper=3).sum()
                ns = min(room, max(1, int(round(share * m.sum()))))
                cm = pick_top(np.where(m, sc, -1), ns, r_, cap=3)
                co = pick_top(np.where(m, age + rr.random(len(te)) * 1e-3, -1), ns, r_, cap=3)
                assert m[cm].all() and m[co].all()
                recs.append(dict(segment=f"{b}s, {a}", seed=s, fold=k, badges=ns, base_rate=y[m].mean(), model=y[cm].mean(),
                                 oldest=y[co].mean(), national=y[nat].mean(),
                                 random=np.mean([y[pick_top(np.where(m, rr.random(len(te)), -1), ns, r_, cap=3)].mean() for _ in range(100)])))
    seg = pd.DataFrame(recs)
    rows = []
    for (a, b) in segs:
        g = seg[seg.segment == f"{b}s, {a}"]
        d = {c: (g.model - g[c]).values for c in ["random", "oldest", "national"]}
        rows.append({"segment": f"{b}s, {a}", "eligible_pets": int((elig & (stv == a) & (spec == b)).sum()),
                     "badges_per_fold": g.badges.mean(), "long_waiter_rate": g.base_rate.mean(), "model": g.model.mean(),
                     "oldest": g.oldest.mean(), "random": g.random.mean(),
                     "model_minus_random": d["random"].mean(), "se_random": se_nb(d["random"]),
                     "offered": d["random"].mean() >= 2 * se_nb(d["random"]),
                     "model_minus_oldest": d["oldest"].mean(), "se_oldest": se_nb(d["oldest"]),
                     "vs_national_rule": d["national"].mean(), "se_national": se_nb(d["national"])})
    segt = pd.DataFrame(rows)
    print(f"national shipped rule: {seg.groupby(['seed', 'fold']).national.first().mean():.3f} of badges reach long waiters")
    print(segt.round(3).to_string(index=False))
    segt.to_csv(ART / "s5_segment_policy.csv", index=False)

# %% [markdown]
# **What it shows.** All five segments pass the gate. Inside a segment the model's badges reach long waiters 46% to 65%
# of the time, against 21% to 34% for random picks among the same pets: +0.21 ± 0.06 for dogs in Penang up to
# +0.35 ± 0.05 for dogs in Kuala Lumpur. Oldest pet first beats random, but the model beats it in every segment, by the
# least for cats in Selangor (+0.09 ± 0.03) and dogs in Penang (+0.10 ± 0.05). The harm is real for one segment: a badge
# moved from the national pool to cats in Selangor reaches a long waiter 10 points less often (46% against 56%, ± 3),
# because few of those cats wait long (20% of the eligible ones, the lowest rate here). The other four segments are
# within 2 standard errors of the national rule. The other five state-and-species pairs are too small to offer (67 to 172
# eligible pets). This says who the badge reaches, not whether a badge shortens a stay, which needs a live test.
