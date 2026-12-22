# CareLedger demo

A static web app: every model runs in the visitor's browser, so hosting is a static site with no inference server.

## Build and run

```
.venv/Scripts/python.exe -I tools/export_dinov2_onnx.py   # 8-bit photo model + vectors for the listing index (CPU, ~35 min)
.venv/Scripts/python.exe -I demo/build_data.py            # data, thresholds, seed appeals, parity fixtures
node demo/test_parity.mjs                                 # browser code vs the Python notebook
python demo/serve.py                                      # http://127.0.0.1:8765, static only
```

With the write gate (Worker + local D1, run from `demo/`):

```
npm install && npm run migrate
npm run dev                                               # http://127.0.0.1:8787, Turnstile test keys
node worker/botsim.mjs                                    # bot and false-block simulation, see its header for the second Worker
```

Inputs: the competition data in `data/` and the notebook outputs in `artifacts/` (`model_ml2_y4_photo.json`, `emb/`).

## Deploy (Cloudflare free plan)

```
npx wrangler login
npx wrangler d1 create careledger          # put the printed database_id in wrangler.toml
npx wrangler d1 migrations apply careledger --remote
npx wrangler deploy                        # prints the workers.dev URL
# create a Turnstile widget for that hostname (dashboard), then:
npx wrangler secret put TURNSTILE_SECRET   # and set TURNSTILE_SITEKEY in wrangler.toml, redeploy
```

## What runs where

| File | What it is |
|---|---|
| `public/ml.js` | Pillow-exact image resize, pHash, DINOv2 input, character TF-IDF, the long-stay logistic regression, appeal pricing, contact-details rule |
| `public/app.js` | Screens, sandbox checkout, ledger (kept in `localStorage`) |
| `worker/index.js` | Write gate: Turnstile check, per-IP and per-actor rate limits, daily caps, sponsor-match caps, idempotency, D1 ledger. Static files never reach it |
| `worker/botsim.mjs` | Bot and false-block simulation against the local Worker only; writes `artifacts/b7_bot_sim.json` |
| `public/models/` | `dinov2_small_w8.onnx` (exported from `facebook/dinov2-small`), `ml2_photo.json` (byte-identical to the notebook export), `text_idf.json`, `policy.json` (thresholds, null distributions, fees, sha256 of the model files) |
| `public/data/` | Derived from the starter data (listing index, seed appeals, photos). **Not committed**; rebuilt by `build_data.py` |

Without a Worker (static host, or Cloudflare error 1027) the page falls back to the local sandbox. The Turnstile site key in `wrangler.toml` and the secret in `.dev.vars` are Cloudflare's public test values; real ones go in at deploy time.

Payments, the sponsor, clinic invoices and payouts are simulated. No card data is collected.

## Third-party components

- ONNX Runtime Web 1.31.1, MIT (`public/vendor/ort/`).
- DINOv2-small weights, Apache-2.0 (Meta), exported and quantised by `tools/export_dinov2_onnx.py`.
- Starter data: PetFinder.my Adoption Prediction, competition use only, not redistributed in this repository.
