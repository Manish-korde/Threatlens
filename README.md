# Threat Intelligence NLP — Prototype

An applied deep learning project that reads a plain-English vulnerability description (the kind security researchers write when they disclose a CVE) and automatically tells you **what kind of vulnerability it is**, **how severe it is**, and **which CWE category it belongs to** — all in one shot.

## The problem we're solving

When a new vulnerability is reported, an analyst usually has to read the description, figure out the attack class (SQL injection? buffer overflow? auth bypass?), guess the severity, and tag it with the right CWE. That's slow, inconsistent, and doesn't scale — the NVD publishes tens of thousands of CVEs every year. We want a model that does this triage automatically from the description text alone.

## How the prototype works

The system is split into two halves: a Python ML pipeline that does the actual learning and prediction, and a Next.js web app that gives analysts a place to paste a description and see the result.

### The ML pipeline (Python)

1. **Load real data.** We use the official NIST NVD JSON 2.0 feed files. Each yearly file (`nvdcve-2.0-<year>.json`) is dropped into `python/data/raw/` and the loader picks it up automatically — no API calls, no scraping. The years 2023–2026 are already in the repo. From each CVE record we extract the English description plus the ground-truth labels we care about: CVSS base score and severity, attack vector / complexity, impact metrics, and the primary CWE id. Reserved/rejected CVEs are filtered out, and duplicate IDs across files are de-duplicated.
2. **Clean and tokenize.** Descriptions get normalized (lowercased, stripped of noise, tokenized). We build a vocabulary from the training set, encode each description into a sequence of token ids, and compute class weights so rare vulnerability types don't get drowned out by common ones.
3. **Train a multi-task model.** Instead of training three separate classifiers (one for type, one for severity, one for CWE), we use **one shared text encoder** with **three small prediction heads** sitting on top. The encoder learns a single representation of the description, and each head turns that representation into one of the three labels. This is more efficient and lets the tasks help each other learn.
4. **Three encoder choices.** The same multi-task wrapper can plug in any of three encoders, so we can compare them:
   - **LSTM** — a classic recurrent baseline.
   - **CNN** — fast convolutional text encoder.
   - **BERT** — a pretrained transformer; expected to be the strongest.
5. **Evaluate.** After training we check accuracy, per-class F1, and a full classification report on a held-out test set so we know which model actually generalizes.
6. **Serve.** The trained model is wrapped in a FastAPI server. It exposes a `/analyze` endpoint: send it a description, and it returns the predicted vulnerability type, severity, and CWE — each with a confidence score. On startup the server also fits a TF-IDF retrieval index over every loaded CVE, so `/analyze` can compare your description against the whole NVD corpus and return the top-K most similar CVEs alongside the prediction. If no trained checkpoint is available, the API still serves retrieval-based analysis end-to-end. A `/stats` endpoint exposes dataset aggregates for the dashboard.

### The web app (Next.js)

The frontend is the analyst-facing piece. It has a landing page that explains the system, an **Analyzer** page where you paste a CVE description and get back the predictions plus a downloadable report, and a **Dashboard** page that visualizes the loaded NVD corpus with animated charts. Both pages call Next.js route handlers that proxy to the FastAPI server.

## Current progress

- **Working end-to-end:** four years of real NVD data (2023–2026, ~126k unique CVEs) are in `python/data/raw/` and auto-discovered by the loader. The FastAPI server loads them on startup, fits a TF-IDF retrieval index, and serves `/analyze`, `/analyze/batch`, `/stats`, and `/health`. The Next.js `/api/analyze` and `/api/stats` routes proxy to it — no more mock.
- **Analyzer UI:** paste any description, get back a summary card (type / severity / CWE / confidence), per-class score bars for each task, the top-K most similar CVEs from the NVD corpus with animated similarity bars, and buttons to download the full report as JSON, Markdown, or print-to-PDF.
- **Dashboard UI:** real stats from the loaded corpus — total CVEs, severity distribution, top vulnerability types, top CWEs, CVSSv3 base-score histogram, per-year CVE volume, recent CVEs table. All charts animate on scroll via framer-motion.
- **Inference modes:** the API runs in retrieval-only mode by default (TF-IDF over NVD). If a trained checkpoint exists at `checkpoints/best_model.pt`, it's loaded on startup and its predictions are included in the response alongside retrieval results (`source: hybrid`).
- **Not done yet:** training a final multi-task checkpoint. Retrieval is the production path right now; the ML model is an additive signal when available.

## How to run it

**Python side**
```bash
cd python
pip install -r requirements.txt
# NVD JSON files for 2023–2026 are already in data/raw/.
# To add more years, drop nvdcve-2.0-<year>.json into data/raw/ — auto-discovered.
python main.py                                            # start API (default mode: serve)
python main.py --mode train --model bert                  # train on all years
python main.py --mode train --model bert --start-year 2024 --end-year 2025
```

First startup takes ~45–60s because the server loads ~126k CVEs and fits the
TF-IDF retrieval index in memory. The API listens on `http://127.0.0.1:8000`.

**Frontend**
```bash
cd client
npm install
npm run dev
```

The Next.js routes call the FastAPI server at `http://127.0.0.1:8000` by
default. Override with the `API_BASE_URL` env var if you run the backend on
a different host or port.

> Heads up: the client uses a non-standard Next.js build — read [client/AGENTS.md](client/AGENTS.md) before editing it.

---

## Guide to the `python/` folder

This section walks through every piece of the Python side so you can navigate
the code without getting lost.

### The one-sentence summary

The Python side is a **machine learning pipeline**: it reads raw NVD
vulnerability data → cleans it up → trains a neural network → serves it as a
web API that the Next.js frontend calls.

There are **3 things you can do with it**:

1. **Train** a model — `python main.py --mode train --model lstm`
2. **Evaluate** a trained model — `python main.py --mode eval --model lstm`
3. **Serve** the API — `python main.py` (this is the default)

### Folder structure

```
python/
├── main.py              ← the single entry point; runs train/eval/serve
├── requirements.txt     ← pip install -r this
│
├── data/                ← everything data-related
│   ├── raw/             ← raw NVD JSON files live here (already in repo)
│   │   ├── nvdcve-2.0-2023.json
│   │   ├── nvdcve-2.0-2024.json
│   │   ├── nvdcve-2.0-2025.json
│   │   └── nvdcve-2.0-2026.json
│   ├── processed/       ← auto-generated: vocab + label encoders
│   │   └── preprocessor.pkl
│   ├── loader.py        ← reads the raw JSON files → DataFrame
│   ├── preprocessor.py  ← cleans text, assigns labels, builds vocab
│   └── dataset.py       ← PyTorch Dataset + DataLoader wrappers
│
├── models/              ← the neural network architectures
│   ├── lstm_model.py    ← BiLSTM encoder
│   ├── cnn_model.py     ← CNN text encoder
│   ├── bert_model.py    ← BERT encoder (wraps HuggingFace)
│   └── multitask.py     ← glues any encoder to 3 prediction heads
│
├── training/            ← training loop + evaluation metrics
│   ├── trainer.py       ← Trainer class (.fit / ._validate)
│   └── evaluate.py      ← Evaluator class (F1, classification report)
│
├── api/                 ← FastAPI web server
│   ├── app.py           ← /analyze, /stats, /health endpoints
│   └── schemas.py       ← request/response Pydantic models
│
├── config/
│   └── config.py        ← every hyperparameter in one place
│
├── utils/
│   └── helpers.py       ← seed, device selection, logging setup
│
└── checkpoints/         ← trained models saved here
    └── best_model.pt    ← the checkpoint the API auto-loads on startup
```

### What each folder actually does

#### `data/` — "get the raw CVEs into a usable shape"

**`data/raw/`** — four JSON files from the official NIST NVD feed. Each file
is one year of CVEs. Together: **126,644 unique vulnerability records**. These
are real, downloaded from nvd.nist.gov. Each file has a `vulnerabilities`
array where each entry has a `cve.descriptions`, `cve.metrics`,
`cve.weaknesses`, etc.

**`data/loader.py`** — scans `data/raw/` for any file named
`nvdcve-2.0-<year>.json` and parses each CVE into a flat dict:

```python
{"cve_id": "...", "description": "...", "cvss_score": 9.8,
 "cvss_severity": "CRITICAL", "primary_cwe": "CWE-79", ...}
```

It deduplicates on `cve_id` and returns a pandas DataFrame. **To add a new
year**, just drop another JSON file into `data/raw/` — the loader picks it up
automatically.

**`data/preprocessor.py`** — takes that DataFrame and does three jobs:

1. **Cleans the text** (lowercase, strip HTML, normalize CVE refs and version
   numbers, remove junk).
2. **Assigns labels** for three tasks:
   - `vuln_type` — rule-based keyword matching (`"buffer overflow"` →
     `"Buffer Overflow"`, `"sql injection"` → `"SQL Injection"`, etc.).
     10 classes.
   - `severity` — derived from the CVSS score in the NVD record. 4 classes
     (LOW / MEDIUM / HIGH / CRITICAL).
   - `cwe` — takes the `primary_cwe` and maps it to one of 15 top categories,
     everything else becomes "Other".
3. **Builds a vocabulary** — top 50,000 tokens by frequency. Each word gets an
   integer ID. Saved to `data/processed/preprocessor.pkl` so the API can reuse
   the exact same mapping later.

**`data/dataset.py`** — wraps the processed DataFrame in a PyTorch `Dataset`
(for LSTM/CNN) or `BERTVulnerabilityDataset` (for BERT, which tokenizes
differently). Then does a stratified 70/15/15 split into train/val/test and
hands back three `DataLoader`s. When you see this in the training logs:

```
DataLoaders created — train: 88650, val: 18997, test: 18997
```

...that's `dataset.py` reporting what it built.

#### `models/` — "the actual neural networks"

Three different text encoders, all interchangeable:

- **`models/lstm_model.py`** — BiLSTM (bidirectional LSTM). Classic RNN.
  Slow on CPU but a well-understood baseline. ~15–19M params.
- **`models/cnn_model.py`** — CNN for text (Kim 2014 style). Parallel filters
  of different sizes (2-grams, 3-grams, 4-grams). **~5–10× faster on CPU**
  than LSTM.
- **`models/bert_model.py`** — wraps HuggingFace `bert-base-uncased`
  (110M params). Strongest accuracy, basically requires a GPU to train.

**`models/multitask.py`** — the glue. It takes *any* of those three encoders
and bolts three small classification "heads" on top:

- head 1: predicts vulnerability type (10 classes)
- head 2: predicts severity (4 classes)
- head 3: predicts CWE category (15 classes)

All three heads share the same encoder representation, so the network learns
*one* understanding of the text that serves all three tasks at once. This is
called **multi-task learning** and it's the key technical choice of the
project.

#### `training/` — "run the training loop"

**`training/trainer.py`** — the `Trainer` class. Its main method is
`fit(train_loader, val_loader)`:

1. For each epoch (default 30):
   - Loop through all training batches — forward pass, compute loss, backprop,
     update weights.
   - Then run validation on `val_loader` — compute F1 for each of the 3 tasks.
   - If the average F1 beat the previous best, save
     `checkpoints/best_model.pt`.
   - If F1 hasn't improved for `patience` epochs (default 5), stop early.

The checkpoint file is a dict with `model_state_dict`, `encoder_type`,
`config`, `best_val_f1`. **This is what gets loaded later by the API server.**

> **Important:** the trainer only logs *once per epoch*, after a full pass
> through all training + validation batches completes. Between
> `Starting training for 30 epochs on cpu` and the first `Epoch 1/30` line
> there is **complete silence by design**. On a CPU this silence can last
> 25–50 minutes for LSTM per epoch. It is not stuck — check Task Manager and
> confirm `python.exe` is at high CPU utilization.

**`training/evaluate.py`** — the `Evaluator` class. Computes macro F1,
per-class F1, and a full sklearn classification report. Used both during
training (for validation) and for the final test-set report after training
finishes.

#### `api/` — "serve the trained model as a web API"

**`api/app.py`** — FastAPI app with three endpoints:

- **`GET /health`** — simple OK check.
- **`GET /stats`** — returns dataset aggregates (126k total, severity
  distribution, top CWEs, CVSS histogram, recent CVEs). The **Dashboard** page
  fetches this.
- **`POST /analyze`** — takes a vulnerability description and returns
  predictions. The **Analyzer** page fetches this.

**The clever bit**: at startup, `app.py` does two things:

1. **Always loads all the NVD CVEs** and fits a **TF-IDF retrieval index**
   (40,000 features, ~126k × 40k sparse matrix, ~71 MB in RAM). That's why
   server cold-start takes 45–60 seconds. This is what powers the
   retrieval-based `/analyze` — no trained model needed, just "find the 5 most
   similar CVEs by TF-IDF cosine similarity and vote."
2. **Optionally** loads a trained model checkpoint from
   `checkpoints/best_model.pt` if one exists. When it does, `/analyze` returns
   *both* retrieval results and model predictions, and the response's `source`
   field flips from `retrieval` to `hybrid`.

So the API **works with or without a trained model**. Without one, you get
TF-IDF retrieval (fast, ~180 ms per query, explainable). With one, you get
retrieval + ML predictions side-by-side.

**`api/schemas.py`** — Pydantic models for request/response validation.

#### `config/config.py` — "every knob in one place"

A dataclass with everything you might want to tune:

- **Data:** `max_seq_length=256`, `max_vocab_size=50000`, `test_size=0.15`,
  `val_size=0.15`
- **LSTM:** `hidden_dim=256`, `num_layers=2`, `dropout=0.3`,
  `bidirectional=True`
- **CNN:** `num_filters=128`, `filter_sizes=[2,3,4]`
- **BERT:** `model_name="bert-base-uncased"`, `learning_rate=2e-5`
- **Training:** `batch_size=32`, `epochs=30`, `learning_rate=1e-3`,
  `patience=5`, `seed=42`

**If you want to change how training behaves, this is the file to edit.**

#### `utils/helpers.py` — "boring plumbing"

`set_seed`, `get_device` (auto-detects CUDA if present), `setup_logging`. No
business logic.

#### `main.py` — "the one command that runs everything"

Parses CLI flags and dispatches to `train`, `evaluate`, or `serve` (default).
Every command hits this file:

```bash
python main.py                                    # serve the API (default)
python main.py --mode train --model lstm          # train LSTM
python main.py --mode train --model cnn           # train CNN
python main.py --mode train --model bert          # train BERT (GPU recommended)
python main.py --mode eval  --model lstm          # evaluate a trained checkpoint
```

Useful flags:

```bash
--start-year 2024        # restrict to a subset of years
--end-year 2025
--epochs 10              # override default 30 epochs
--batch-size 32          # override batch size
--lr 1e-3                # override learning rate
```

### How the three modes connect

```
                         ┌─────────────────────────┐
                         │   data/raw/*.json       │ ← NVD feeds (in repo)
                         └───────────┬─────────────┘
                                     │
                                     ▼
                         ┌─────────────────────────┐
                         │   data/loader.py        │
                         │   NVDJSONLoader.load()  │
                         └───────────┬─────────────┘
                                     │  DataFrame of 126k CVEs
                                     ▼
                         ┌─────────────────────────┐
                         │  data/preprocessor.py   │
                         │  clean + label + vocab  │
                         └───────────┬─────────────┘
                                     │  DataFrame with labels + token ids
                                     ▼
                        ┌──────────────────────────────┐
                        │                              │
                        ▼                              ▼
          ┌──────────────────────┐        ┌─────────────────────────┐
          │   data/dataset.py    │        │    api/app.py           │
          │   PyTorch DataLoaders│        │  fit TF-IDF retrieval   │
          └──────────┬───────────┘        │  (lifespan startup)     │
                     │                    └───────────┬─────────────┘
                     ▼                                │
          ┌──────────────────────┐                    │
          │  models/multitask.py │                    │
          │  encoder + 3 heads   │                    │
          └──────────┬───────────┘                    │
                     │                                │
                     ▼                                │
          ┌──────────────────────┐                    │
          │ training/trainer.py  │                    │
          │ fit → checkpoint     │                    │
          └──────────┬───────────┘                    │
                     │                                │
                     ▼                                │
       checkpoints/best_model.pt ──────── optional ───┤
                                                      │
                                                      ▼
                                        ┌─────────────────────────┐
                                        │   /analyze  /stats      │
                                        │   (consumed by Next.js) │
                                        └─────────────────────────┘
```

### Training commands — copy-paste cheatsheet

Every training run saves to the **same** file `checkpoints/best_model.pt`, so
if you train multiple models back-to-back you must rename in between or each
run overwrites the previous.

**CPU-friendly path (recommended without a GPU):**

```bash
cd python

# 1. CNN — fastest, 20-40 min on CPU
python main.py --mode train --model cnn --epochs 10
mv checkpoints/best_model.pt checkpoints/best_cnn.pt

# 2. LSTM — 45-90 min per epoch on CPU (slow but classic baseline)
python main.py --mode train --model lstm --epochs 5
mv checkpoints/best_model.pt checkpoints/best_lstm.pt

# 3. Pick the winner for the API to serve
cp checkpoints/best_cnn.pt checkpoints/best_model.pt

# 4. Start the API
python main.py
```

**BERT on Google Colab (the only realistic way to train BERT without a local GPU):**

1. Upload the `python/` folder to a Colab notebook with GPU runtime enabled.
2. In a cell:

   ```python
   %cd /content/python
   !pip install -q torch transformers scikit-learn pandas tqdm fastapi uvicorn pydantic
   !python main.py --mode train --model bert --epochs 3
   ```

3. Download the resulting `checkpoints/best_model.pt` and
   `data/processed/preprocessor.pkl` back to your laptop.

**Quick smoke test (minutes, not hours):**

```bash
python main.py --mode train --model cnn --start-year 2026 --end-year 2026 --epochs 3
```

~12k CVEs × 3 epochs on CPU ≈ under 10 minutes.

### Expected training cost per architecture

| Model | Params | CPU (per epoch) | GPU (per epoch) |
|-------|--------|-----------------|-----------------|
| CNN   | ~12M   | 5–10 min        | ~30 s           |
| LSTM  | ~19M   | 25–50 min       | 2–5 min         |
| BERT  | ~110M  | 4–8 h (impractical) | 3–8 min   |

Default is 30 epochs with `patience=5` early stopping, so the realistic number
of epochs actually run is usually 6–12.

### Checkpoint resume behavior

**The trainer does NOT auto-resume.** If you Ctrl+C a training run and rerun
the same command:

1. All 126k CVEs get re-loaded from scratch (~20 s).
2. The vocab gets rebuilt and `data/processed/preprocessor.pkl` is
   overwritten.
3. A fresh, randomly-initialized model is created.
4. Training starts from epoch 1 again.

However — if at least **one epoch completed** before you killed the run,
`checkpoints/best_model.pt` on disk already holds real trained weights. The
API will use them on next startup. Back it up to keep it safe:

```bash
cp checkpoints/best_model.pt checkpoints/best_lstm_e1.pt
```

### Wiring a trained model into the API

Nothing special needed — `python main.py --mode serve` (or just `python main.py`)
detects `checkpoints/best_model.pt` automatically and loads it on startup.
Look for this line in the server logs to confirm:

```
INFO api.app: Model loaded: lstm from checkpoints/best_model.pt
```

After that, every `/analyze` response includes a `model_prediction` block
alongside the retrieval results, and the response's `summary.source` flips
from `"retrieval"` to `"hybrid"`. The Analyzer UI shows both side-by-side.

If you instead see:

```
INFO api.app: No trained checkpoint found — running in retrieval-only mode.
```

...the file isn't at `checkpoints/best_model.pt` — copy it there:

```bash
cp checkpoints/best_cnn.pt checkpoints/best_model.pt
```

Then restart the API.
