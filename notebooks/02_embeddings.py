# %% [markdown]
# # 02: image and text embeddings (GPU)
# Embeds every main photo (Adoption train + test, Pawpularity train), a second photo of 2,000 sampled pets,
# and 7 documented synthetic edits of the same 2,000 main photos. Also embeds descriptions plus 3 synthetic
# text edits. Outputs feed notebook 03 (near-duplicate evaluation, long-stay model, match policy).
#
# Image models: two strong references (SigLIP 2 base, DINOv2 base) and two small enough to run in a browser
# (DINOv2 small, MobileNetV3 small). Text: multilingual-e5-small (browser-sized) and Qwen3-Embedding-0.6B (strong).
# All weights are Apache-2.0 or MIT.

# %%
import glob
import hashlib
import io
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageOps


def pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


try:
    import imagehash
except ImportError:
    pip("imagehash")
    import imagehash
try:
    import timm
except ImportError:
    pip("timm")
    import timm
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    pip("sentence-transformers")
    from sentence_transformers import SentenceTransformer
import transformers
from transformers import AutoModel, AutoTokenizer


def find_root():
    for pat in ["/kaggle/input/*/petfinder-adoption-prediction", "/kaggle/input/*/*/petfinder-adoption-prediction",
                "data/petfinder-adoption-prediction", "../data/petfinder-adoption-prediction"]:
        hits = glob.glob(pat)
        if hits:
            return Path(hits[0]).parent
    raise FileNotFoundError("petfinder-adoption-prediction not found")


ROOT = find_root()
ADO, PAW = ROOT / "petfinder-adoption-prediction", ROOT / "petfinder-pawpularity-score"
OUT = Path("/kaggle/working/emb") if Path("/kaggle/working").exists() else Path("artifacts/emb")
OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("root", ROOT, "| device", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "",
      "| torch", torch.__version__, "| transformers", transformers.__version__, "| timm", timm.__version__)
N_SAMPLE, SEED = 2000, 0

# %% [markdown]
# ## 1. Image list and synthetic edits
# Edits mimic how a copied listing photo changes when someone re-posts it: crop (70-90% of the area kept),
# rotation 5-15 degrees, mirror, half-size re-save at JPEG quality 25, phone-screenshot letterbox,
# colour/brightness change, and crop + colour + JPEG together. Each edit uses an RNG seeded by its key, so the
# images are identical on every run. `photo2` is a different photo of the same pet (`<PetID>-2.jpg`).

# %%
TRANSFORMS = ["crop", "rotate", "flip", "jpeg", "screenshot", "color", "combo"]


def edit(im, t, r):
    w, h = im.size
    if t == "crop":
        s = r.uniform(0.70, 0.90) ** 0.5
        cw, ch = max(1, int(w * s)), max(1, int(h * s))
        x, y = r.integers(0, w - cw + 1), r.integers(0, h - ch + 1)
        return im.crop((x, y, x + cw, y + ch))
    if t == "rotate":
        return im.rotate(float(r.uniform(5, 15) * r.choice([-1, 1])), resample=Image.BILINEAR, fillcolor=(0, 0, 0))
    if t == "flip":
        return ImageOps.mirror(im)
    if t == "jpeg":
        im = im.resize((max(1, w // 2), max(1, h // 2)), Image.BILINEAR)
        b = io.BytesIO()
        im.save(b, "JPEG", quality=25)
        return Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    if t == "screenshot":
        H = max(int(w * 19.5 / 9), int(h * 1.3))
        c = Image.new("RGB", (w, H), (255, 255, 255) if r.random() < 0.5 else (0, 0, 0))
        c.paste(im, (0, (H - h) // 2))
        return c
    if t == "color":
        im = ImageEnhance.Brightness(im).enhance(r.uniform(0.7, 1.3))
        im = ImageEnhance.Contrast(im).enhance(r.uniform(0.7, 1.3))
        return ImageEnhance.Color(im).enhance(r.uniform(0.6, 1.4))
    if t == "combo":
        return edit(edit(edit(im, "crop", r), "color", r), "jpeg", r)
    raise ValueError(t)


tr = pd.read_csv(ADO / "train" / "train.csv")
te = pd.read_csv(ADO / "test" / "test.csv")
rows = []  # key, set, path, transform, source PetID
for name, d, folder in [("train_main", tr, "train_images"), ("test_main", te, "test_images")]:
    for p in d.PetID:
        f = ADO / folder / f"{p}-1.jpg"
        if f.exists():
            rows.append((p, name, f, "none", p))
rows += [(f.stem, "paw", f, "none", "") for f in sorted((PAW / "train").glob("*.jpg"))]
main_tr = [r for r in rows if r[1] == "train_main"]
rng = np.random.default_rng(SEED)
sample = [main_tr[k][0] for k in sorted(rng.choice(len(main_tr), N_SAMPLE, replace=False))]
for p in sample:
    f = ADO / "train_images" / f"{p}-1.jpg"
    rows += [(f"{p}#{t}", "synthetic", f, t, p) for t in TRANSFORMS]
    f2 = ADO / "train_images" / f"{p}-2.jpg"
    if f2.exists():
        rows.append((f"{p}#photo2", "photo2", f2, "none", p))
img = pd.DataFrame(rows, columns=["key", "set", "path", "transform", "src"])
print(img.groupby("set").size().to_dict())


def load(row):
    key, _, path, t, _ = row
    try:
        im = Image.open(path).convert("RGB")
        if t != "none":
            im = edit(im, t, np.random.default_rng(int(hashlib.md5(key.encode()).hexdigest()[:8], 16)))
        ph = str(imagehash.phash(im))
        x = np.asarray(im.resize((224, 224), Image.BICUBIC), dtype=np.uint8)
        return torch.from_numpy(x.copy()).permute(2, 0, 1), ph, True
    except Exception as e:  # unreadable image: keep the row, zero vector, flagged
        print("unreadable", key, type(e).__name__)
        return torch.zeros(3, 224, 224, dtype=torch.uint8), "", False


# %% [markdown]
# ## 2. Image embeddings
# Every image is resized to 224x224 once (no centre crop, so borders and letterboxing stay visible to the model)
# and normalised per model. Vectors are L2-normalised and stored as float16.

# %%
IMNET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
SPECS = {
    "siglip2_b16": ("hf_siglip", "google/siglip2-base-patch16-224", ((0.5,) * 3, (0.5,) * 3)),
    "dinov2_b": ("hf_dino", "facebook/dinov2-base", IMNET),
    "dinov2_s": ("hf_dino", "facebook/dinov2-small", IMNET),
    "mnv3_s": ("timm", "mobilenetv3_small_100.lamb_in1k", IMNET),
}
models = {}
for k, (kind, mid, _) in SPECS.items():
    m = timm.create_model(mid, pretrained=True, num_classes=0) if kind == "timm" else AutoModel.from_pretrained(mid)
    models[k] = m.eval().to(DEV)
    print(k, mid, f"{sum(p.numel() for p in m.parameters()) / 1e6:.1f}M params")


@torch.no_grad()
def embed(k, x):
    kind, _, (mean, std) = SPECS[k]
    x = (x.to(DEV).float() / 255 - torch.tensor(mean, device=DEV)[:, None, None]) / torch.tensor(std, device=DEV)[:, None, None]
    with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
        m = models[k]
        if kind == "hf_siglip":
            out = m.get_image_features(pixel_values=x)
            out = out if torch.is_tensor(out) else out.pooler_output
        elif kind == "hf_dino":
            out = m(pixel_values=x).pooler_output
        else:
            out = m(x)
    return torch.nn.functional.normalize(out.float(), dim=-1).cpu().numpy().astype(np.float16)


E = {k: [] for k in SPECS}
phash, ok, secs = [], [], {k: 0.0 for k in SPECS}
t0, B = time.time(), 128
with ThreadPoolExecutor(8) as ex:
    for s in range(0, len(img), B):
        res = list(ex.map(load, img.iloc[s:s + B].itertuples(index=False)))
        x = torch.stack([r[0] for r in res])
        phash += [r[1] for r in res]
        ok += [r[2] for r in res]
        for k in SPECS:
            t = time.time()
            E[k].append(embed(k, x))
            if DEV == "cuda":
                torch.cuda.synchronize()
            secs[k] += time.time() - t
        if s % (B * 40) == 0:
            print(f"{s}/{len(img)} images, {time.time() - t0:.0f}s")
img["phash"], img["ok"] = phash, ok
img["path"] = img.path.map(lambda p: str(Path(p).relative_to(ROOT)))
img.to_csv(OUT / "images.csv", index=False)
for k in SPECS:
    np.save(OUT / f"img_{k}.npy", np.concatenate(E[k]))
print("GPU images/s:", {k: round(len(img) / v) for k, v in secs.items()}, f"| total {time.time() - t0:.0f}s")
del models
torch.cuda.empty_cache()

# %% [markdown]
# ## 3. Text embeddings
# Descriptions of all Adoption pets, plus 3 synthetic edits of 2,000 sampled descriptions with at least 10 words:
# keep the first 60% of words, shuffle sentence order, and replace the pet's name and every number.

# %%
def text_edit(s, t, name, r):
    words = s.split()
    if t == "trunc60":
        return " ".join(words[:max(1, int(len(words) * 0.6))])
    if t == "shuffle":
        sents = [x for x in s.replace("!", ".").replace("?", ".").split(".") if x.strip()]
        r.shuffle(sents)
        return ". ".join(x.strip() for x in sents) + "."
    if t == "rename":
        out = s.replace(str(name), "Bobo") if isinstance(name, str) and len(name) > 1 else s
        return "".join(str(r.integers(0, 10)) if c.isdigit() else c for c in out)
    raise ValueError(t)


ado = pd.concat([tr.assign(set="train"), te.assign(set="test")])
ado["Description"] = ado.Description.fillna("").astype(str)
txt = [(p, s, d, "none", p) for p, s, d in zip(ado.PetID, ado.set, ado.Description)]
cand = tr[tr.Description.fillna("").str.split().str.len() >= 10]
rng = np.random.default_rng(SEED + 1)
for _, row in cand.iloc[sorted(rng.choice(len(cand), N_SAMPLE, replace=False))].iterrows():
    r = np.random.default_rng(int(hashlib.md5(row.PetID.encode()).hexdigest()[:8], 16))
    txt += [(f"{row.PetID}#{t}", "synthetic", text_edit(row.Description, t, row.Name, r), t, row.PetID)
            for t in ("trunc60", "shuffle", "rename")]
txt = pd.DataFrame(txt, columns=["key", "set", "text", "transform", "src"])
print(txt.groupby("set").size().to_dict())

tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small")
e5 = AutoModel.from_pretrained("intfloat/multilingual-e5-small").eval().to(DEV)
out, t = [], time.time()
with torch.no_grad():
    for s in range(0, len(txt), 256):
        b = tok(["query: " + x for x in txt.text.iloc[s:s + 256]], padding=True, truncation=True, max_length=512, return_tensors="pt").to(DEV)
        with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
            h = e5(**b).last_hidden_state.float()
        m = b["attention_mask"][..., None].float()
        out.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu().numpy().astype(np.float16))
np.save(OUT / "txt_e5_small.npy", np.concatenate(out))
print(f"e5-small {len(txt) / (time.time() - t):.0f} texts/s")
del e5
torch.cuda.empty_cache()

t = time.time()
qw = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device=DEV, model_kwargs={"torch_dtype": torch.float16})
qw.max_seq_length = 512
q = qw.encode(txt.text.tolist(), batch_size=32, normalize_embeddings=True, show_progress_bar=False)
np.save(OUT / "txt_qwen3_06b.npy", q.astype(np.float16))
print(f"qwen3-0.6B {len(txt) / (time.time() - t):.0f} texts/s")
txt.drop(columns="text").to_csv(OUT / "texts.csv", index=False)
txt[txt.set == "synthetic"].to_csv(OUT / "texts_synthetic.csv", index=False)
print(sorted(p.name for p in OUT.iterdir()))
