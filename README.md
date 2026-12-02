# Housing Horizon

A Temporal Fusion Transformer that forecasts one of five housing-stability tiers for a whānau. The portal loads the fitted weights in the browser and classifies an uploaded JSON file.

This is a research prototype on an Auckland panel of **100 whānau × 36 observed months** (December 2023–November 2026) in **`data/panel_100.xlsx`** (sheet **Panel**; **Forecast** rows are dropped). The published seed-**42** bundle was trained from that workbook. It is not a determination of homelessness, eligibility, or who should receive support.

To train on another extract, replace **`data/panel_100.xlsx`** with a compatible workbook (same column schema) or refresh it with `scripts/fetch_panel_100.sh`, then rerun training (see **Run**). The older 500-whānau synthetic path (`data/panel.xlsx`, `python -m housing_tft.simulate`) remains in the repo for experiments but is not what the portal ships today.

## Technology stack

The project splits work across three runtimes: **Python** fits and evaluates the model, **Node** checks that the browser port matches PyTorch, and the **browser** runs inference on exported weights. Nothing in the dashboard depends on a heavyweight ML framework at request time.

### At a glance

| Phase | What runs | Main technologies |
|---|---|---|
| Panel data | Read `data/panel_100.xlsx` (or legacy `data/panel.xlsx`) | Python 3.12+, **pandas** + **openpyxl**, **NumPy** |
| Training | Fit TFT, early stop, export `web/model/` | **PyTorch**, NumPy, stdlib `json` / `argparse` |
| Scorecard & baselines | Compare TFT to simpler rules and forests | NumPy, **scikit-learn** (`RandomForestClassifier`) |
| CLI classify | One-off JSON classification on CPU | PyTorch (`artifacts/tft.pt`) |
| Local portal | Static files + optional on-demand refit | `http.server`, ES modules, **vanilla JavaScript** |
| Deployed portal | Hosted dashboard without Torch | **Vercel** serverless `Handler`, pre-built `model.json` |
| Correctness | PyTorch vs JavaScript forward pass | **Node.js** ES modules, `tests/parity.mjs` |

### Languages and runtimes

**Python (3.12+)** is the single language for data loading, windowing, training, metrics, baselines, and the local HTTP server (`web/serve.py`). The package layout under `src/housing_tft/` keeps the TFT, data pipeline, and export logic in one place so `PYTHONPATH=src` is enough for scripts and tests without installing a wheel.

**JavaScript (ES modules, no bundler)** implements the same forward pass as `model.py` in `web/tft.js` and drives the dashboard in `web/app.js`. Modules load directly in the browser (`import` in HTML). We avoided React or a chart library because the UI is mostly tables, SVG, and a few custom plots; fewer dependencies make the PyTorch parity story easier to maintain.

**Node.js** is only used offline for `tests/parity.mjs`. It imports `web/tft.js` the same way the browser does and compares logits to values saved at export time. That catches drift between training and the portal without running a headless browser.

### Libraries and frameworks (why and where)

**NumPy** appears everywhere arrays matter: train/val/test splits, z-scoring, batch indexing in `train.py`, simulation in `simulate.py`, and metric aggregation in `metrics.py`. It is the common dtype between pandas, PyTorch, and scikit-learn.

**PyTorch (≥2.2)** trains the Temporal Fusion Transformer from a random init in `model.py` and `train.py`. We use ordinary `nn.Module` pieces (embeddings, `nn.LSTM`, linear layers, dropout) rather than a high-level forecasting package so the architecture stays small, explicit, and copyable into JavaScript. Optimisation uses **AdamW**, a cosine learning-rate schedule, and `nn.functional.cross_entropy` with horizon and class weights defined in code—not a separate trainer framework. After training, weights go to `artifacts/tft.pt` for the CLI and to `web/model/model.json` for the browser.

**pandas** (with **openpyxl** for `.xlsx`) is imported only in `data.load_panel` to read the Auckland panel workbook (`Panel` sheet, forecast rows dropped). Tabular IO fits council-style extracts better than hand-parsed CSV. Install openpyxl alongside pandas when you train from Excel; simulation output uses the stdlib `csv` module instead.

**scikit-learn** is scoped to **baselines**, not the TFT. `RandomForestClassifier` and a persistence rule give the scorecard something familiar to compare against (`baselines.py`, wired from `train.py`). Forests need only snapshot features at the origin; they do not model 12-month futures the way the TFT does.

**Python standard library** covers the rest of the backend: `unittest` in `tests/test_core.py`, `ThreadingHTTPServer` / `SimpleHTTPRequestHandler` for local hosting, `threading.Lock` so one seed refit at a time, `json` for payloads and exported bundles, and `pathlib` for paths. No Flask or FastAPI—the API is three JSON routes on the same process that serves static files.

### Web front end and assets

**HTML5 + CSS** (`index.html`, `styles.css`, `brand.css`, `kotahitanga.css`) deliver the portal and the TFT explainer page. **Google Fonts** (Fira Sans, Fira Mono) match a readable council/research tone. **Inline and DOM-built SVG** (including attention and score visuals in `app.js` and diagrams in `tft-explore.html`) replace Chart.js or D3: the plots are bespoke and must stay in sync with exported attention tensors.

**JSON** is the interchange format end to end: uploaded whānau history, `model.json` (config, scaler, vocabularies, base64 float32 weights), `metrics.json`, `cohort.json`, and seed bundles under `web/model/seeds/`. Base64 keeps one file per seed easy to cache and deploy without a binary artifact pipeline in the browser.

### Deployment

**Vercel** (`pyproject.toml` / `web/pyproject.toml`, entrypoint `serve:Handler`) hosts the static site and reuses the same `Handler` class as local development. Production cannot refit arbitrary seeds without PyTorch on the platform, so published seeds are pre-trained bundles; the slider only triggers training when you run `python3 serve.py` locally. Torch is deliberately kept out of the Vercel function dependencies comment in `pyproject.toml` for that reason.

### What we deliberately did not use

- **No browser PyTorch or ONNX runtime**—inference runs in pure JS so the page stays fast and small after `loadModel`.
- **No third-party TFT implementation**—the Lim et al. (2021) structure is coded twice (Python + JS) for reproducibility and parity tests.
- **No SPA framework**—the dashboard is static HTML plus modules; seed changes and uploads are `fetch` calls to `/api/*`.

## Tiers

1. Severely Deprived (Acute Homelessness)
2. Unstable / Transitional
3. At Risk (Housing Insecure)
4. Subsidised / Assisted Stability
5. Stable / Market Secure

`stability_tier` is the target. It is not a model input. The workbook lists **50** named columns in `spec.py`; **35** are TFT predictors after governance and outcome routing (see **Model**).

## Split

On the 100-whānau panel, seed **42** puts **80** whānau in the training pool and **20** on held-out test (80/20). Seed **43** reserves **16** of the 80 for early stopping, so weights are fit on **64**. No whānau appears in more than one group. The seed slider in the dashboard refits that same cut for any integer from 0 to 100 when you run training locally with `--n-train 80`.

The headline window in the published bundle is history December 2024–November 2025 (`time_idx` 13–24 at origin **November 2025**) and a forecast through November 2026. The loss emphasises the 3-, 6- and 12-month steps.

Known-future lease months count down from the origin. A later renewal is not shown to the model, because that would leak the housing outcome.

## Run

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m unittest tests.test_core
PYTHONPATH=src python -m housing_tft.train --panel data/panel_100.xlsx --n-train 80
PYTHONPATH=src python -m housing_tft.classify web/examples/sample-history.json
cd web && python3 serve.py
```

Open `http://127.0.0.1:8765`. Node can check that the browser forward pass matches PyTorch:

```bash
node tests/parity.mjs
```

## Compute footprint

Training records wall time, peak process RAM, device (CPU / Apple MPS / CUDA), parameter count, and a **rough** training-energy estimate in `web/model/metrics.json` under `compute_footprint`. Energy is **not** from a power meter: it is `wall_seconds × assumed_average_watts` for the device class (documented in the JSON).

| Phase | Typical published bundle (100 whānau, seed 42) |
|------|-----------------------------------------------|
| Training | ~23 s on Apple Silicon (MPS), **~218 MB peak RSS**, 490k parameters, **~0.18 Wh** estimated |
| PyTorch inference | **~0.45 ms / whānau** per forward (CPU batch benchmark in `resources.py`) |
| Portal inference | **~8 ms / whānau** in `web/tft.js` after `model.json` is loaded (no GPU) |
| Artifacts | `model.json` **~2.5 MiB**; full static bundle **~4.1 MiB** JSON + **~1.9 MiB** `artifacts/tft.pt` |

Refresh metrics without retraining:

```bash
PYTHONPATH=src python -m housing_tft.resources --bundle web/model
```

**Figure 13** on `/report` tabulates the same fields and shows bundle size bars. The dashboard does not use a GPU; hosts serve pre-exported weights only.

Refresh `data/panel_100.xlsx` from the published Google Sheet:

```bash
bash scripts/fetch_panel_100.sh
```

## JSON

One month, a list of months, or `{"history":[...]}`. Each month should carry the **workbook field names** defined in `src/housing_tft/spec.py` (the same columns as the **Panel** sheet). Include `time_idx` (**1** = December 2023 in the 100-whānau panel) when you have it, so the published calendar and support-place path can be rebuilt. Twelve monthly rows are the encoder length the model was trained on. A shorter history is repeated to fill that length, and the page says so.

## Model

The network is the Lim, Arık, Loeff and Pfister (2021) Temporal Fusion Transformer, written as ordinary PyTorch modules in `src/housing_tft/model.py` and trained from a random start. Nothing is loaded from a library checkpoint or a pretrained transformer. The same math is copied in `web/tft.js`, so the portal can run the fitted weights without PyTorch.

Each example is one whānau, cut into a 12-month history and a 12-month forecast. **35** features are TFT predictors on the tensor path (static, known-future, and observed inputs). Columns with roles **audit** (`ethnicity`) and **context** (`major_event_context`) are for monitoring and the portal, not predictors. **Outcome** columns (arrears, overcrowding, moves, emergency-housing stay, deprivation category) may appear in **history** because they already happened; they are not copied into the future. `stability_tier` is the label only.

| Stream | When the model may see it | Examples |
|---|---|---|
| Static | Once, for the whole window | Tenure, age band, local board, NZDep, household type, disability |
| Observed | Only in the 12 history months | Income, rent burden, local rents, macro series (plus past outcomes in history) |
| Known future | History and the 12 forecast months | Calendar, holidays, benefit indexation, planned support places, lease countdown |

Past outcome columns are allowed in the history, because they already happened. They are not copied into the future. A lease of 99 stays 99 (no fixed term). Any other lease counts down from the last observed month and does not renew. A renewal would tell the model something about the housing outcome.

Numbers are z-scored with the mean and standard deviation of the **64** training whānau. Categories become embedding indices. Index 0 means unknown; the real vocabulary starts at 1.

### Forward pass

Width is small on purpose: each token is 32-dimensional (`d_model=32`), the gated-residual hidden size is 48, and attention has 4 heads.

1. **Each variable gets its own embedding.** A numeric feature is one learned scale-and-shift into 32 dimensions, `x * w + b`, with a separate `w` and `b` per column. A category uses `nn.Embedding`. After this, a month is a stack of 32-d vectors, one per variable, not one flat vector.
2. **Variable selection compresses that stack.** A gated residual network looks at all the embeddings and emits a softmax weight per variable. A second set of gated residuals, one per variable, rewrites each embedding. The weighted sum is a single 32-d vector for that time step. The same block runs three times: once for the static features, once per history month, once per future month. The static vector is turned into a context (`c_s`) that the history and future selectors can see, so who this whānau is changes which monthly variables get weight.
3. **Four static contexts, not one.** From that static summary the model builds `c_s` (the selection context), `c_e` (added back into every time step later), and the LSTM’s starting hidden state and cell state.
4. **One LSTM reads the past, then the future.** It is `nn.LSTM`, one layer, 32 units. The encoder runs over the 12 selected history vectors, starting from the static state. The decoder continues from the encoder’s final state and reads only the 12 selected known-future vectors. The forget-gate bias starts at 1, so a new network does not immediately wipe its memory. `manual_lstm` is the same cell written out gate by gate (input, forget, cell, output) so the JavaScript port can match PyTorch.
5. **Static enrichment, then attention.** A gated residual adds `c_e` to every encoder and decoder step. Interpretable multi-head attention then lets each forecast month look backward. Each head has its own query and key. All heads share one value projection, and the four attention maps are averaged into one. That average is what the portal plots. The mask is causal on the future: forecast month 1 can see the 12 history months plus itself, month 2 can see one step further, and so on. It cannot see later forecast months.
6. **Two gated skips, then two heads.** Attention is added back onto the decoder sequence through a GLU gate and layer norm. A position-wise gated residual runs, then a second gate. `now_head` reads the last enriched history month and classifies the tier at the origin. `head` reads each of the 12 fused decoder steps and classifies the tier for that future month. Class 0 is tier 1 through class 4, tier 5. Both biases start at the log of the training class frequencies, so the untrained model already guesses the common tiers.

The gated residual is the paper’s GRN: a linear layer, ELU, dropout, a second linear layer, then a gate that splits into `a * sigmoid(b)`, plus a skip connection and layer norm. Dropout is 0.1 in training and off at evaluation.

### Training

`src/housing_tft/train.py` fits that module with AdamW (learning rate `1e-3`, weight decay `1e-4`), a cosine schedule, and gradient clipping at 1. The loss is cross-entropy:

`0.5 * (current-month loss) + (average over the 12 future months)`

Future months are not equal. Months 3, 6, and 12 have weights 2, 3, and 2. Rare tiers get a larger class weight, the square root of inverse frequency. Early stopping watches macro-F1 at month 6 on the **16** validation whānau, and restores the best weights. The **20** test whānau are never used to fit or to stop.

The scorecard next to the TFT is not part of the network. It is a “tier stays the same” rule, plus two linear models on the last month (one of them also sees the 3- and 6-month changes). On this panel most whānau do not change tier in six months, so those baselines are the comparison the page reports.

### Browser port

After training, every tensor is written into `web/model/model.json` as base64 float32, along with the scaler, vocabularies, and feature names. `web/tft.js` repeats the embeddings, variable selection, LSTM, attention, gates, and both heads. `node tests/parity.mjs` checks that a browser forward pass matches PyTorch. The architecture is small and explicit enough to reimplement exactly, and the server that serves the portal does not carry Torch.