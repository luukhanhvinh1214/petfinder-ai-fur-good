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
df["log_desc_words"] = np.log1p(df.desc_words)
for c in ["Age", "Quantity", "Fee"]:
    df["log_" + c] = np.log1p(df[c])
NUM = ["log_Age", "log_Quantity", "log_Fee", "VideoAmt", "PhotoAmt", "has_name", "log_desc_words"]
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
def oof_lr(y, extra=None):
    """Out-of-fold P(y) for every seed; `extra(tr, te) -> (Xtr, Xte)` adds fold-fitted columns."""
    P, aucs = np.zeros((len(df), len(SEEDS))), []
    for s in SEEDS:
        for k in range(K):
            tr, te = np.where(F[:, s] != k)[0], np.where(F[:, s] == k)[0]
            Xtr, Xte = df.iloc[tr][NUM + CAT].copy(), df.iloc[te][NUM + CAT].copy()
            num = list(NUM)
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
                P4img = P_  # shipped candidate: the browser already runs DINOv2-S for the duplicate check
            d = a - base
            abl.append(dict(target=y, model="LR tab " + v, auc=a.mean(), delta=d.mean(), se_nb=se_nb(d),
                            folds_better=int((d > 0).sum())))
            print(abl[-1])
    abl = pd.DataFrame(abl)
    abl.to_csv(ART / "b3_embedding_ablation.csv", index=False)
    print(abl.round(4).to_string(index=False))

    # Shipped model = LR + DINOv2-S photo: its calibration and its weakest subgroups
    p4i = P4img.mean(1)
    _, ece_i, slope_i, icpt_i = calib(df.y4.values, p4i)
    print(f"photo model: pooled AUC {roc_auc_score(df.y4, p4i):.4f}  ECE {ece_i:.4f}  slope {slope_i:.3f}  intercept {icpt_i:.3f}")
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
    pd.DataFrame([{"model": "LR tab", "ece": ece4, "slope": slope4}, {"model": "LR tab + DINOv2-S", "ece": ece_i, "slope": slope_i}]).to_csv(ART / "b3_calibration.csv", index=False)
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
    POL += ["model + photo (DINOv2-S), max 3 per rescuer", "model + photo within unmet need, max 3 per rescuer"]
recs = []
for s in SEEDS:
    for k in range(K):
        te = np.where(F[:, s] == k)[0]
        y, p, r_, age, need = df.y4.values[te], P4[te, s], df.RescuerID.values[te], df.Age.values[te], df.need.values[te]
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
# ## 10. Export the photo-aware model (LR + 32 PCA components of the DINOv2-small photo vector)
# The browser computes the same DINOv2-small vector it already needs for the duplicate check (224x224 resize, no crop,
# ImageNet normalisation, CLS output, L2-normalised), projects it with the PCA below, then applies the LR.

# %%
if "P4img" in globals():
    Mimg = emb_rows("img_dinov2_s")
    pca = PCA(32, random_state=0).fit(Mimg)
    cols = [f"e{i}" for i in range(32)]
    Xall = df[NUM + CAT].copy()
    Xall[cols] = pca.transform(Mimg)
    final2 = lr_pipe(NUM + cols, CAT).fit(Xall, df.y4)
    ct2, lr2 = final2.named_steps["columntransformer"], final2.named_steps["logisticregression"]
    sc2, oh2 = ct2.named_transformers_["n"], ct2.named_transformers_["c"]
    c2 = lr2.coef_[0]
    nn = len(NUM) + 32
    spec2 = {"target": spec["target"], "intercept": float(lr2.intercept_[0]), "preprocess": spec["preprocess"],
             "image": {"model": "facebook/dinov2-small", "input": "224x224 RGB, no crop, ImageNet mean/std, CLS, L2-normalised",
                       "pca_mean": pca.mean_.round(7).tolist(), "pca_components": pca.components_.round(7).tolist()},
             "numeric": {c: {"mean": float(mu), "scale": float(sd), "w": float(w)} for c, mu, sd, w in zip(NUM + cols, sc2.mean_, sc2.scale_, c2[:nn])},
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
