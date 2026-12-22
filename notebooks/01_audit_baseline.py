# %% [markdown]
# # B1: duplicate/leak audit, frozen folds, baselines
# Runs end-to-end on CPU. Local: `.venv/Scripts/python.exe -I notebooks/01_audit_baseline.py`.
# On Kaggle it reads `/kaggle/input/petfinder-ai-fur-good` and writes to `/kaggle/working/artifacts`.
# AdoptionSpeed (data page of petfinder-adoption-prediction): 0 same day, 1 = 1-7 d, 2 = 8-30 d,
# 3 = 31-90 d, 4 = not adopted after 100 d. Targets: y4 = class 4; y30 = classes 3-4 (not adopted within 30 d).

# %%
import hashlib
import io
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imagehash
import lightgbm as lgb
import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse import coo_matrix, csr_matrix, hstack
from scipy.sparse.csgraph import connected_components
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

KAGGLE = Path("/kaggle/input/petfinder-ai-fur-good")
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA = KAGGLE if KAGGLE.exists() else ROOT / "data"
OUT = Path("/kaggle/working/artifacts") if KAGGLE.exists() else ROOT / "artifacts"
ADO, PAW = DATA / "petfinder-adoption-prediction", DATA / "petfinder-pawpularity-score"
(OUT / "dups").mkdir(parents=True, exist_ok=True)
(OUT / "folds").mkdir(parents=True, exist_ok=True)
SEEDS, K = range(5), 5
# Pre-registered (set from the duplicate audit below, before any model was fit):
IMG_LINK_D = 6        # pHash Hamming distance that links two rescuers
TXT_LINK_WORDS = 10   # identical normalized description of >= this many words links two rescuers

df = pd.read_csv(ADO / "train" / "train.csv")
print(df.shape, df.AdoptionSpeed.value_counts().sort_index().to_dict())
df["y4"] = (df.AdoptionSpeed == 4).astype(int)
df["y30"] = (df.AdoptionSpeed >= 3).astype(int)
print("prevalence y4 %.3f  y30 %.3f" % (df.y4.mean(), df.y30.mean()))


# %% [markdown]
# ## 1. Image duplicates: pHash of the main photo (`<PetID>-1.jpg`)

# %%
def hash_one(p):
    try:
        b = p.read_bytes()
        with Image.open(io.BytesIO(b)) as im:
            return hashlib.md5(b).hexdigest(), str(imagehash.phash(im))
    except Exception as e:  # corrupt/unreadable image: keep the row, no hash
        print("unreadable", p.name, type(e).__name__)
        return None, None


def hash_dir(ids, paths, cache):
    if cache.exists():
        return pd.read_csv(cache, dtype=str)
    t = time.time()
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(hash_one, paths))
    h = pd.DataFrame({"id": ids, "md5": [r[0] for r in res], "phash": [r[1] for r in res]})
    h.to_csv(cache, index=False)
    print(f"hashed {len(h)} images in {time.time() - t:.0f}s")
    return h


def to_u64(hexes):
    return np.array([int(x, 16) for x in hexes], dtype=np.uint64)


def near_pairs(a, b=None, maxd=10, block=1024):
    """All (i, j, d) with Hamming(a[i], b[j]) <= maxd; i < j when b is None."""
    same, b = b is None, a if b is None else b
    I, J, D = [], [], []
    for s in range(0, len(a), block):
        d = np.bitwise_count(a[s:s + block, None] ^ b[None, :])
        i, j = np.nonzero(d <= maxd)
        dd = d[i, j]
        i = i + s
        if same:
            keep = i < j
            i, j, dd = i[keep], j[keep], dd[keep]
        I.append(i); J.append(j); D.append(dd)
    return np.concatenate(I), np.concatenate(J), np.concatenate(D).astype(int)


main = ADO / "train_images"
has = df.PetID.map(lambda p: (main / f"{p}-1.jpg").exists())
ah = hash_dir(df.PetID[has].tolist(), [main / f"{p}-1.jpg" for p in df.PetID[has]], OUT / "dups" / "phash_adoption_main.csv")
ah = ah.dropna(subset=["phash"]).merge(df[["PetID", "RescuerID", "Type", "Breed1", "Age"]], left_on="id", right_on="PetID")
print("pets", len(df), "with main photo", int(has.sum()), "hashed", len(ah))

i, j, d = near_pairs(to_u64(ah.phash))
pairs = pd.DataFrame({"PetID_a": ah.PetID.values[i], "PetID_b": ah.PetID.values[j], "d": d,
                      "RescuerID_a": ah.RescuerID.values[i], "RescuerID_b": ah.RescuerID.values[j],
                      "same_md5": ah.md5.values[i] == ah.md5.values[j]})
pairs["cross"] = pairs.RescuerID_a != pairs.RescuerID_b
for c in ["Type", "Breed1", "Age"]:
    pairs["same_" + c] = ah[c].values[i] == ah[c].values[j]
pairs.to_csv(OUT / "dups" / "adoption_image_pairs_d10.csv", index=False)

rows = [("md5 identical bytes", pairs.same_md5.sum(), (pairs.same_md5 & pairs.cross).sum())]
for t in (0, 6, 10):
    m = pairs.d <= t
    rows.append((f"pHash d<={t}", m.sum(), (m & pairs.cross).sum()))
img_tab = pd.DataFrame(rows, columns=["definition", "pairs", "cross_rescuer_pairs"])
print(img_tab.to_string(index=False))

# Sanity proxy for "same pet" (not a precision estimate; B5 labels pairs by hand):
# true duplicates should agree on species/breed/age far more often than random pairs.
rng = np.random.default_rng(0)
ri, rj = rng.integers(0, len(ah), 20000), rng.integers(0, len(ah), 20000)
proxy = pairs.assign(bucket=pd.cut(pairs.d, [-1, 0, 3, 6, 8, 10])).groupby("bucket", observed=True).agg(
    n=("d", "size"), cross=("cross", "mean"), same_Type=("same_Type", "mean"),
    same_Breed1=("same_Breed1", "mean"), same_Age=("same_Age", "mean"))
proxy.index = proxy.index.astype(str)
proxy.loc["random pairs"] = [len(ri), np.nan] + [(ah[c].values[ri] == ah[c].values[rj]).mean() for c in ["Type", "Breed1", "Age"]]
print(proxy.round(3).to_string())


# %% [markdown]
# ## 2. Description duplicates (lowercase, punctuation -> space, collapse whitespace)

# %%
def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(s).lower())).strip()


df["desc_norm"] = df.Description.fillna("").map(norm)
df["desc_words"] = df.desc_norm.str.split().str.len()
g = df[df.desc_norm != ""].groupby("desc_norm").agg(n=("PetID", "size"), n_resc=("RescuerID", "nunique"), words=("desc_words", "first"))
g = g[g.n >= 2]
txt_rows = [(f"identical text, >= {w} words", (g.words >= w).sum(), ((g.words >= w) & (g.n_resc >= 2)).sum())
            for w in (1, 5, TXT_LINK_WORDS)]
txt_tab = pd.DataFrame(txt_rows, columns=["definition", "groups", "cross_rescuer_groups"])
print(txt_tab.to_string(index=False))
print("cross-rescuer duplicate texts (shortest first):")
for t, r in g[g.n_resc >= 2].sort_values("words").iterrows():
    print(f"  n={r.n} resc={r.n_resc} words={r.words}: {t[:90]!r}")
dg = df[df.desc_norm.isin(g.index)][["PetID", "RescuerID", "desc_words", "desc_norm"]].copy()
dg["group"] = dg.desc_norm.map({t: k for k, t in enumerate(g.index)})
dg.drop(columns="desc_norm").sort_values("group").to_csv(OUT / "dups" / "adoption_desc_dup_groups.csv", index=False)

# %% [markdown]
# ## 3. Pawpularity <-> Adoption shared images

# %%
paw_imgs = sorted((PAW / "train").glob("*.jpg")) if PAW.exists() else []
if paw_imgs:
    ph = hash_dir([p.stem for p in paw_imgs], paw_imgs, OUT / "dups" / "phash_pawpularity.csv").dropna(subset=["phash"])
    i, j, d = near_pairs(to_u64(ph.phash), to_u64(ah.phash), maxd=6)
    pp = pd.DataFrame({"paw_id": ph.id.values[i], "PetID": ah.PetID.values[j], "RescuerID": ah.RescuerID.values[j],
                       "d": d, "same_md5": ph.md5.values[i] == ah.md5.values[j]})
    pp.to_csv(OUT / "dups" / "paw_adoption_pairs_d6.csv", index=False)
    for name, m in [("md5", pp.same_md5), ("pHash d=0", pp.d == 0), ("pHash d<=6", pp.d <= 6)]:
        print(f"Paw<->Adoption {name}: pairs {m.sum()}, paw images {pp.paw_id[m].nunique()}, "
              f"adoption pets {pp.PetID[m].nunique()}, rescuers {pp.RescuerID[m].nunique()}")
else:
    print("Pawpularity images not present: overlap check skipped")

# %% [markdown]
# ## 4. Groups (union-find over RescuerIDs linked by cross-rescuer duplicates) and frozen folds

# %%
resc = {r: k for k, r in enumerate(df.RescuerID.unique())}
e_img = pairs[(pairs.d <= IMG_LINK_D) & pairs.cross][["RescuerID_a", "RescuerID_b"]].to_numpy()
links = [tuple(x) for x in e_img]
for _, grp in dg[dg.desc_words >= TXT_LINK_WORDS].groupby("group"):
    r = grp.RescuerID.unique()
    links += [(r[0], x) for x in r[1:]]
a = np.array([resc[x] for x, _ in links], dtype=int)
b = np.array([resc[y] for _, y in links], dtype=int)
n_comp, comp = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(resc),) * 2), directed=False)
df["group_rescuer"] = df.RescuerID.map(resc)
df["group_dup"] = comp[df.group_rescuer]
sz = df.groupby("group_dup").RescuerID.nunique()
df["merged"] = df.group_dup.map(sz) > 1
print(f"links {len(links)}; rescuers {len(resc)} -> groups {n_comp}; merged groups {(sz > 1).sum()} "
      f"covering {df.merged.sum()} pets; largest group {df.group_dup.value_counts().max()} pets "
      f"(largest single rescuer {df.group_rescuer.value_counts().max()})")


def make_folds(groups):
    F = np.zeros((len(df), len(SEEDS)), dtype=int)
    for s in SEEDS:
        cv = StratifiedKFold(K, shuffle=True, random_state=s) if groups is None else StratifiedGroupKFold(K, shuffle=True, random_state=s)
        for k, (_, te) in enumerate(cv.split(df, df.AdoptionSpeed, groups)):
            F[te, s] = k
    return F


FOLDS = {"dup": make_folds(df.group_dup), "rescuer": make_folds(df.group_rescuer), "random": make_folds(None)}
fo = df[["PetID", "RescuerID", "group_dup", "AdoptionSpeed"]].copy()
for name, F in FOLDS.items():
    for s in SEEDS:
        fo[f"fold_{name}_s{s}"] = F[:, s]
fo.to_csv(OUT / "folds" / "folds_b1.csv", index=False)
for name in ("dup", "rescuer"):  # no group may span folds
    for s in SEEDS:
        col = df.group_dup if name == "dup" else df.group_rescuer
        assert pd.Series(FOLDS[name][:, s]).groupby(col.values).nunique().max() == 1
print("fold class balance (dup, seed 0):")
print(pd.crosstab(FOLDS["dup"][:, 0], df.AdoptionSpeed, normalize="index").round(3))

# %% [markdown]
# ## 5. Baselines
# Every encoder/vectorizer is fit on the training fold only. LightGBM uses fixed, untuned parameters.

# %%
df["has_name"] = df.Name.notna().astype(int)
df["log_desc_words"] = np.log1p(df.desc_words)
for c in ["Age", "Quantity", "Fee"]:
    df["log_" + c] = np.log1p(df[c])
NUM = ["log_Age", "log_Quantity", "log_Fee", "VideoAmt", "PhotoAmt", "has_name", "log_desc_words"]
CAT = ["Type", "Gender", "Vaccinated", "Dewormed", "Sterilized", "State", "Color1", "Color2", "Color3", "Breed1", "Breed2", "MaturitySize", "FurLength", "Health"]
TREE = ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize", "FurLength", "Vaccinated",
        "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt", "has_name", "desc_words"]


def lr(num, cat):
    ct = ColumnTransformer([("n", StandardScaler(), num),
                            ("c", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10), cat)])
    return make_pipeline(ct, LogisticRegression(C=1.0, max_iter=3000))


def fit_predict(model, tr, te, y, seed):
    if model == "prevalence":
        return np.full(len(te), df[y].values[tr].mean())
    if model.startswith("lr"):
        m = lr(["log_Age"], ["Type"]) if model == "lr_age_species" else lr(NUM, CAT)
        m.fit(df.iloc[tr], df[y].values[tr])
        return m.predict_proba(df.iloc[te])[:, 1]
    # lgbm_tab_tfidf
    tf = TfidfVectorizer(min_df=3, max_features=20000, ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32)
    Xtr = hstack([csr_matrix(df.iloc[tr][TREE].values.astype(np.float32)), tf.fit_transform(df.desc_norm.values[tr])]).tocsr()
    Xte = hstack([csr_matrix(df.iloc[te][TREE].values.astype(np.float32)), tf.transform(df.desc_norm.values[te])]).tocsr()
    m = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=30, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.3, reg_lambda=1.0, random_state=seed, n_jobs=-1, verbose=-1)
    m.fit(Xtr, df[y].values[tr])
    return m.predict_proba(Xte)[:, 1]


def ece(y, p, bins=10):  # equal-width bins on [0, 1]
    b = np.minimum((p * bins).astype(int), bins - 1)
    return sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in np.unique(b))


def run(model, y, scheme):
    oof, recs = np.zeros((len(df), len(SEEDS))), []
    for s in SEEDS:
        F = FOLDS[scheme][:, s]
        for k in range(K):
            tr, te = np.where(F != k)[0], np.where(F == k)[0]
            p = fit_predict(model, tr, te, y, s)
            oof[te, s] = p
            yt = df[y].values[te]
            recs.append(dict(model=model, target=y, scheme=scheme, seed=s, fold=k, auc=roc_auc_score(yt, p),
                             brier=brier_score_loss(yt, p), ece=ece(yt, p)))
    return pd.DataFrame(recs), oof


MODELS = ["prevalence", "lr_age_species", "lr_tab", "lgbm_tab_tfidf"]
res, OOF = [], {}
for y in ("y4", "y30"):
    for model in MODELS:
        t = time.time()
        r, OOF[(model, y, "dup")] = run(model, y, "dup")
        res.append(r)
        print(f"{y} {model:16s} AUC {r.auc.mean():.4f}  ({time.time() - t:.0f}s)")
res = pd.concat(res)


# %% [markdown]
# ## 6. Results: mean +- SE over 25 folds (5 folds x 5 seeds), paired delta vs LR(age+species)
# SE_naive = sd/sqrt(25). Folds of different seeds reuse the same rows, so SE_naive is too small;
# SE_nb is the Nadeau-Bengio corrected SE, sd*sqrt(1/25 + n_test/n_train), and is the one used for decisions.

# %%
def se(x):
    return x.std(ddof=1) / np.sqrt(len(x))


def se_nb(x):
    return x.std(ddof=1) * np.sqrt(1 / len(x) + 1 / (K - 1))


M = ("auc", "brier", "ece")
summary = res.groupby(["target", "model"], sort=False).agg(**{f"{m}_mean": (m, "mean") for m in M}, **{f"{m}_se": (m, se) for m in M})
print(summary.round(4).to_string())

base = res[res.model == "lr_age_species"].set_index(["target", "seed", "fold"])
deltas = []
for (y, model), r in res.groupby(["target", "model"], sort=False):
    r = r.set_index(["target", "seed", "fold"])
    for m in M:
        dlt = r[m] - base.loc[r.index, m]
        deltas.append(dict(target=y, model=model, metric=m, delta=dlt.mean(), se_naive=se(dlt), se_nb=se_nb(dlt)))
deltas = pd.DataFrame(deltas)
print(deltas[deltas.model != "lr_age_species"].round(4).to_string(index=False))

# %% [markdown]
# ## 7. Leakage measurement: best model under raw-RescuerID folds (no duplicate merge) and random folds
# Paired per seed on the same rows: pooled out-of-fold AUC (all pets and the pets in merged groups).

# %%
best = summary["auc_mean"].groupby("target").idxmax()
leak = []
for y, (_, model) in best.items():
    for scheme in ("rescuer", "random"):
        r, OOF[(model, y, scheme)] = run(model, y, scheme)
        res = pd.concat([res, r])
        for subset, m in [("all", np.ones(len(df), bool)), ("merged", df.merged.values)]:
            yy = df[y].values[m]
            a_dup = np.array([roc_auc_score(yy, OOF[(model, y, "dup")][m, s]) for s in SEEDS])
            a_alt = np.array([roc_auc_score(yy, OOF[(model, y, scheme)][m, s]) for s in SEEDS])
            dl = a_alt - a_dup
            leak.append(dict(target=y, model=model, scheme=scheme, subset=subset, n=int(m.sum()), auc_dup=a_dup.mean(),
                             auc_alt=a_alt.mean(), delta=dl.mean(), se=se(dl)))
leak = pd.DataFrame(leak)
print(leak.round(4).to_string(index=False))
res.to_csv(OUT / "b1_fold_metrics.csv", index=False)

# %% [markdown]
# ## 8. Gate G1: any honest-split AUC above 0.80 means stop and audit leakage

# %%
honest = res[res.scheme.isin(["dup", "rescuer"])].groupby(["target", "model", "scheme"]).auc.mean()
print("max honest-split AUC %.4f" % honest.max())
if (honest > 0.80).any():
    sys.exit("G1 FAILED: AUC > 0.80 under a group split; audit leakage before going on")
print("G1 passed")
