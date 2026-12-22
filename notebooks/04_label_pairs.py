# %% [markdown]
# # 04: real cross-rescuer pairs flagged at the 1% operating point, for hand labelling
# Every pair of main photos from different rescuers that DINOv2-small or pHash flags at the threshold that holds 1% of
# honest listings (same procedure as notebook 03, section 5). Writes `artifacts/label/pairs.csv` and contact sheets
# (20 pairs per PNG) for a human to label each pair: same animal / different animal / unsure.

# %%
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DATA, EMB, OUT = ROOT / "data", ROOT / "artifacts" / "emb", ROOT / "artifacts" / "label"
OUT.mkdir(parents=True, exist_ok=True)
ADO = DATA / "petfinder-adoption-prediction"
im = pd.read_csv(EMB / "images.csv")
tr, te = pd.read_csv(ADO / "train" / "train.csv"), pd.read_csv(ADO / "test" / "test.csv")
info = pd.concat([tr.assign(split="train"), te.assign(split="test")]).set_index("PetID")
gidx = im.index[im.set.isin(["train_main", "test_main"]) & im.ok].values
G = im.loc[gidx].reset_index(drop=True)
R = info.RescuerID[G.key].values
A = np.load(EMB / "img_dinov2_s.npy").astype(np.float32)[gidx]
H = np.array([int(x, 16) for x in G.phash], dtype=np.uint64)

cos_null, d_null, pairs = np.empty(len(G)), np.empty(len(G)), []
for s in range(0, len(G), 1024):
    r = np.arange(s, min(s + 1024, len(G)))
    S = A[r] @ A.T
    D = np.bitwise_count(H[r, None] ^ H[None, :]).astype(np.float32)
    cross = R[r][:, None] != R[None, :]
    known = D <= 6
    cos_null[r] = np.where(cross & ~known, S, -np.inf).max(1)
    d_null[r] = np.where(cross & ~known, D, np.inf).min(1)
    upper = np.arange(len(G))[None, :] > r[:, None]  # each pair once
    i, j = np.nonzero(cross & upper & ((S >= 0.5) | (D <= 16)))
    pairs.append(pd.DataFrame({"a": r[i], "b": j, "cos": S[i, j], "d": D[i, j]}))
pairs = pd.concat(pairs, ignore_index=True)


def thr_hi(null, rate=0.01):
    s = np.sort(null)
    v = np.unique(s)
    return v[(1 - np.searchsorted(s, v, side="left") / len(s)) <= rate].min()


t_cos = thr_hi(cos_null)
t_d = -thr_hi(-d_null)
print(f"thresholds at 1% hold: DINOv2-S cosine >= {t_cos:.4f}; pHash distance <= {t_d:.0f}")
pairs["flag_dino"] = pairs.cos >= t_cos
pairs["flag_phash"] = pairs.d <= t_d
pairs["exact"] = pairs.d <= 6
pairs = pairs[pairs.flag_dino | pairs.flag_phash].reset_index(drop=True)
for c in ["a", "b"]:
    pairs[f"{c}_pet"] = G.key.values[pairs[c]]
    pairs[f"{c}_path"] = G.path.values[pairs[c]]
    for f in ["Type", "Breed1", "Age", "Name", "RescuerID"]:
        pairs[f"{c}_{f}"] = info[f].reindex(pairs[f"{c}_pet"]).values
pairs["bucket"] = np.select([pairs.exact, pairs.flag_dino & pairs.flag_phash, pairs.flag_dino], ["pHash<=6 (exact)", "both", "DINOv2 only"], "pHash only")
pairs = pairs.sort_values(["bucket", "cos"], ascending=[True, False]).reset_index(drop=True)
pairs["pair_id"] = np.arange(len(pairs))
pairs["label"] = ""
print(pairs.bucket.value_counts().to_string())
pairs.drop(columns=["a", "b"]).to_csv(OUT / "pairs.csv", index=False)


def thumb(p, size=150):
    try:
        im_ = Image.open(DATA / p).convert("RGB")
        im_.thumbnail((size, size))
        return im_
    except Exception:
        return Image.new("RGB", (size, size), (200, 0, 0))


todo = pairs[pairs.bucket != "pHash<=6 (exact)"]
for k in range(0, len(todo), 20):
    chunk = todo.iloc[k:k + 20]
    sheet = Image.new("RGB", (4 * 330, 5 * 185), "white")
    dr = ImageDraw.Draw(sheet)
    for n, row in enumerate(chunk.itertuples()):
        x, y = (n % 4) * 330, (n // 4) * 185
        sheet.paste(thumb(row.a_path), (x + 5, y + 20))
        sheet.paste(thumb(row.b_path), (x + 165, y + 20))
        dr.text((x + 5, y + 3), f"#{row.pair_id} cos {row.cos:.2f} d {row.d:.0f} {row.bucket}", fill="black")
    sheet.save(OUT / f"sheet_{k // 20:02d}.png")
print(f"{len(todo)} pairs to label on {int(np.ceil(len(todo) / 20))} sheets in {OUT}")
