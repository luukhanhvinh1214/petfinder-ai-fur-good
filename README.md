# CareLedger — PetFinder.my AI Fur Good

**CareLedger** is a digital vet-care fundraising system built for the [PetFinder.my – AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) Kaggle Hackathon.

[Live demo](https://careledger.careledger-demo.workers.dev) · [Public notebook](https://www.kaggle.com/code/khnhvinhlu/careledger-analysis-behind-the-demo)

## Overview

CareLedger turns pet adoption listings into priced, itemised vet-care appeals (such as vaccines, deworming, and spay/neuter), settled against clinic invoices. All ML models run directly in the visitor's browser for near-zero hosting and inference cost:

- **Waiting-time prediction**: Estimates the probability a pet will remain unadopted after 100 days using listing attributes and client-side DINOv2 photo embeddings, directing sponsor match funds to harder-to-place pets first.
- **Duplicate & fraud checks**: Flags cross-rescuer photo and description reuse using pHash, DINOv2 similarity, and character n-gram TF-IDF, alongside contact-detail rules and Cloudflare Turnstile/rate-limit write gates.
- **Zero-server inference**: Models (`dinov2_small_w8.onnx`, `ml2_photo.json`, `text_idf.json`) execute in-browser via ONNX Runtime Web, hosted as a static site with a lightweight Cloudflare Worker + D1 ledger.

## Repository Structure

```text
.
├── demo/                   # Web app (static frontend, client-side ML, Cloudflare Worker & D1 migrations)
│   ├── public/             # Frontend assets, browser ML code, exported models, ONNX Runtime Web
│   ├── worker/             # Cloudflare Worker write gate & bot simulation
│   ├── migrations/         # D1 SQLite schema migrations
│   └── README.md           # Detailed demo build, run, and deployment guide
├── notebooks/              # Data audit, embeddings, model validation, and policy analysis
│   ├── careledger_analysis.ipynb
│   └── 01–04_*.py          # Modular training & evaluation scripts
└── requirements.txt        # Python dependencies for analysis notebooks
```

## Quick Start

### Python environment (notebooks & analysis)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Demo web app
See [demo/README.md](demo/README.md) for full instructions on building local data fixtures, running parity tests, and deploying to Cloudflare Workers.

```bash
cd demo
npm install
npm run migrate
npm run dev
```

## Data & Simulation Note

- Competition starter data (*PetFinder.my Adoption Prediction*) is **not** included in this repository.
- Payments, sponsor match pools, and clinic payouts in the demo are simulated for demonstration purposes; no card data is collected.

## License

Code is under the [MIT License](LICENSE); documentation is under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party components keep their own licenses, listed in [demo/README.md](demo/README.md#third-party-components).
