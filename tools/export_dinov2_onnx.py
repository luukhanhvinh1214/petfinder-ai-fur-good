"""Export facebook/dinov2-small (Apache-2.0) to ONNX, store its weights in 8 bits for the browser, and embed the
gallery + synthetic queries with that model, so the demo's thresholds come from the model it actually ships.

Weight-only 8-bit (MatMulNBits, block 128, activations in fp32) was chosen over dynamic int8 quantisation: on
64 photos its vectors match the notebook's at cosine 0.9995 (min 0.9989) against 0.991 (min 0.986), and they do not
change with batch size or CPU, so the browser (batch 1, wasm) and this script give the same vectors. 4-bit: 0.920.

Run: .venv/Scripts/python.exe -I tools/export_dinov2_onnx.py   (CPU, ~35 min)
Out: demo/public/models/dinov2_small_w8.onnx, artifacts/emb_onnx/img_dinov2_s_w8.npy (rows = images.csv rows,
     zeros for rows not embedded), artifacts/b6_onnx_parity.txt
"""
import logging
import hashlib
import io
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps

ROOT = Path(__file__).resolve().parents[1]
ADO = ROOT / "data" / "petfinder-adoption-prediction"
FP32 = ROOT / "artifacts" / "onnx" / "dinov2_small_fp32.onnx"
INT8 = ROOT / "demo" / "public" / "models" / "dinov2_small_w8.onnx"
OUT = ROOT / "artifacts" / "emb_onnx" / "img_dinov2_s_w8.npy"
MODEL, REV = "facebook/dinov2-small", "main"


def export():
    import torch
    from transformers import AutoModel

    class Pooled(torch.nn.Module):  # CLS token after the final layer norm = HF pooler_output, as in notebook 02
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            return self.m(pixel_values=pixel_values).pooler_output

    m = Pooled(AutoModel.from_pretrained(MODEL, revision=REV).eval())
    FP32.parent.mkdir(parents=True, exist_ok=True)
    x = torch.zeros(1, 3, 224, 224)
    torch.onnx.export(m, (x,), str(FP32), input_names=["pixel_values"], output_names=["pooler_output"],
                      dynamic_axes={"pixel_values": {0: "n"}, "pooler_output": {0: "n"}}, opset_version=17, dynamo=False)
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    logging.getLogger("onnxruntime.quantization").setLevel(logging.WARNING)
    INT8.parent.mkdir(parents=True, exist_ok=True)
    q = MatMulNBitsQuantizer(onnx.load(str(FP32)), bits=8, block_size=128, is_symmetric=True)
    q.process()
    q.model.save_model_to_file(str(INT8), False)
    print(f"8-bit model {INT8.stat().st_size / 2**20:.1f} MiB sha256 {hashlib.sha256(INT8.read_bytes()).hexdigest()[:16]}")


# copied from notebooks/02_embeddings.py so the synthetic queries are the same images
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


MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def load(row):
    im = Image.open(ROOT / "data" / row.path).convert("RGB")
    if row.transform != "none":
        im = edit(im, row.transform, np.random.default_rng(int(hashlib.md5(row.key.encode()).hexdigest()[:8], 16)))
    x = np.asarray(im.resize((224, 224), Image.BICUBIC), dtype=np.float32) / 255
    return ((x - MEAN) / STD).transpose(2, 0, 1)


def embed():
    import onnxruntime as ort
    im = pd.read_csv(ROOT / "artifacts" / "emb" / "images.csv")
    rows = np.where(im.set.isin(["train_main", "test_main", "synthetic", "photo2"]) & im.ok)[0]
    sess = ort.InferenceSession(str(INT8), providers=["CPUExecutionProvider"])
    E = np.load(OUT) if OUT.exists() else np.zeros((len(im), 384), np.float16)
    todo = [i for i in rows if not E[i].any()]
    print(f"{len(rows)} rows, {len(todo)} to embed")
    with ThreadPoolExecutor(4) as ex:
        for s in range(0, len(todo), 64):
            idx = todo[s:s + 64]
            x = np.stack(list(ex.map(load, im.iloc[idx].itertuples(index=False))))
            y = sess.run(None, {"pixel_values": x})[0]
            E[idx] = (y / np.linalg.norm(y, axis=1, keepdims=True)).astype(np.float16)
            if s % 3200 == 0:
                print(s, flush=True)
                np.save(OUT, E)
    np.save(OUT, E)
    ref = np.load(ROOT / "artifacts" / "emb" / "img_dinov2_s.npy").astype(np.float32)
    c = (E[rows].astype(np.float32) * ref[rows]).sum(1)
    msg = (f"8-bit ONNX vs notebook (PyTorch fp16 on T4) cosine over {len(rows)} images: mean {c.mean():.5f}, "
           f"p1 {np.quantile(c, 0.01):.5f}, min {c.min():.5f}")
    print(msg)
    (ROOT / "artifacts" / "b6_onnx_parity.txt").write_text(msg + "\n")


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if not INT8.exists() or "--export" in sys.argv:
        export()
    embed()
