# DocRestore

DocRestore cleans up degraded images of printed documents (blur, noise, stains, background marks) with variational autoencoders (VAEs), and checks whether the cleaned pages are easier to read for OCR.

The project started as a controlled comparison of two small VAEs. It grew into a comparison of 14 approaches, which showed why the original VAEs lose thin strokes and why a common fix makes a VAE stop using its latent code. It ends with a VAE design that fixes both problems. That winning VAE is exported and runs in a Streamlit app next to the two original models.

The full technical write-up, with every model, metric and result, is in **[docs/REPORT.md](docs/REPORT.md)**.

## Contents

- [What was done](#what-was-done)
- [The models](#the-models)
- [How the winner was chosen](#how-the-winner-was-chosen)
- [Results](#results)
- [The app](#the-app)
- [Run it yourself](#run-it-yourself)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)

## What was done

The work ran in five stages. All the code for stages 2–5 now lives in one notebook, [notebooks/05_final.ipynb](notebooks/05_final.ipynb).

1. **Baseline vs residual VAE** ([notebooks/01_docrestore_final.ipynb](notebooks/01_docrestore_final.ipynb)). Two VAEs of identical size (6,361 parameters) were trained on the same data. The *baseline* redraws the whole page; the *residual* VAE predicts a correction that is added to the input. The residual VAE won on every image metric (test gradient MAE 0.0472 vs 0.0521, PSNR 20.91 vs 19.14 dB). Both models, however, erased thin character strokes (for example `e` became `c`).
2. **Architecture ablation.** Why are strokes lost? The original VAEs compress a 128 × 128 patch into a 32 × 32 latent. Adding a full-resolution convolution branch fixed the stroke loss: validation gradient MAE fell from 0.0522 to about 0.041. But in all 18 such runs **the VAE stopped using its latent**: swapping latent codes between pages changed nothing (*posterior collapse*). The branch did all the work, so the model was effectively a plain CNN.
3. **VAEs that keep their latent.** The project had to stay a VAE, so three designs were tried that force the latent to do real work:
   - **High-resolution-latent VAE (`hires_lat8`):** no bypass branch, a single downsampling step (latent 8 × 64 × 64) and dilated full-resolution layers.
   - **Conditional VAE (`cvae`):** the encoder sees the clean page during training.
   - **Free bits + branch dropout (`detail_fb`):** the collapse-prone design, regularised to keep the latent in use.
4. **Heteroscedastic VAE (`hires_het`).** `hires_lat8` was extended to also predict a per-pixel variance, trained with a Gaussian likelihood, to try to obtain calibrated uncertainty.
5. **Final comparison and export** ([notebooks/05_final.ipynb](notebooks/05_final.ipynb)). All 14 approaches were trained with 3 seeds each under identical conditions. A selection rule fixed in advance picked the winner, which was evaluated on a freshly generated holdout set, exported and added to the app. The app was then prepared for Streamlit Community Cloud.

## The models

All models restore 128 × 128 grayscale patches; full pages are processed as overlapping tiles. All VAEs are trained with `MSE + 0.001 × KL`, except where noted.

| Model | Type | Parameters | Idea |
|---|---|---:|---|
| `baseline` | VAE | 6,361 | Encoder → 4 × 32 × 32 latent → decoder draws the page (sigmoid output) |
| `residual` | VAE | 6,361 | Same network, but output = input + tanh(correction) |
| `cnn` | CNN (control) | 4,945 | Four dilated 3 × 3 convolutions at full resolution, residual output, no latent |
| `detail` (+5 variants) | VAE + bypass | 6,324–15,225 | Residual VAE plus a full-resolution CNN branch; variants: size-matched, U-Net skip, 8-channel latent, resize-convolution, gated output |
| `detail_fb` | VAE + bypass | 6,324 | Size-matched `detail` with free bits, KL warm-up and random branch dropout |
| `hires_lat4` / **`hires_lat8`** | VAE | 8,441 / **9,601** | One downsampling step, dilated full-resolution layers, latent 4 or 8 × 64 × 64, no bypass |
| `hires_het` | VAE | 9,746 | `hires_lat8` that also predicts per-pixel variance (Gaussian NLL loss) |
| `cvae` | Conditional VAE | 10,953 | Posterior q(z \| degraded, clean) in training, learned prior p(z \| degraded) at inference, plus a CNN branch |

![Baseline VAE versus residual VAE](docs/architecture_vae_vs_residual_vae.png)

**Why `hires_lat8` works:** it has no path around the latent apart from the residual "input + correction". Every correction must therefore be decoded from `z`, so the latent cannot collapse. Downsampling only once (128 → 64), instead of twice (128 → 32), keeps the stroke detail the original VAEs lost.

## How the winner was chosen

The rule was written into the notebook before any results were looked at:

1. **The latent must be in use.** The *latent swap test* decodes each patch with the latent code of a patch from a different page. If the error rises by at least 10% (swap ratio ≥ 1.10) in **every** seed, the VAE uses its latent.
2. Among the VAEs that pass, the one with the **lowest mean validation gradient MAE** (3 seeds) wins, and its best seed is exported.

| Model | Min swap ratio (3 seeds) | Latent used? | Validation gradient MAE ↓ |
|---|---:|:---:|---:|
| `detail`, `detail_skip`, `detail_gate`, `detail_resize`, `detail_lat8`, `detail_small` | 1.00 | no | 0.0407–0.0428 |
| `cvae` | 1.00 | no | 0.0409 |
| **`hires_lat8`** | **5.25** | **yes** | **0.0408** |
| `hires_lat4` | 5.33 | yes | 0.0414 |
| `detail_fb` | 1.18 | yes (weakly) | 0.0424 |
| `residual` | 2.44 | yes | 0.0522 |
| `hires_het` | 1.74 | yes | 0.0542 |
| `baseline` | 4.65 | yes | 0.0584 |
| `cnn` (control, not a VAE) | – | – | 0.0410 |

**Winner: `hires_lat8`**, seed 42 (9,601 parameters). It matches the plain CNN (0.0408 vs 0.0410) while remaining a working VAE.

## Results

**Fresh holdout benchmark.** 30 newly generated invoice-style pages with exact transcripts, under four conditions: mild, moderate and severe blur + noise, and stains (a condition never seen in training). The holdout was used once, after the winner was chosen. Model numbers are means over 3 seeds; OCR uses Tesseract (`--psm 6`).

| Method | PSNR (dB) ↑ | SSIM ↑ | CER ↓ | WER ↓ | Number accuracy ↑ |
|---|---:|---:|---:|---:|---:|
| No restoration | 19.59 | 0.714 | 14.7% | 24.7% | 75.2% |
| Median background removal (classical) | 23.82 | 0.923 | 8.6% | 19.2% | 80.0% |
| Baseline VAE | 24.62 | 0.943 | 7.0% | 17.9% | 81.5% |
| Residual VAE | 25.82 | 0.963 | 6.4% | 16.8% | 81.8% |
| Plain CNN (control) | 28.84 | 0.974 | 4.7% | 12.9% | 86.8% |
| `cvae` (latent unused) | 29.22 | 0.975 | 4.4% | 11.9% | 87.2% |
| `hires_het` | 24.16 | 0.936 | 7.9% | 17.9% | 80.8% |
| **`hires_lat8` (winner)** | **28.97** | **0.979** | **4.5%** | **12.7%** | **86.7%** |

Paired page-bootstrap 95% confidence intervals for the winner:

- **vs the residual VAE:**
  - PSNR: **+3.14 dB** [2.97, 3.32]
  - CER: **−1.9 points** [−2.3, −1.4]
  - Number accuracy: **+4.9 points** [3.7, 6.2]
- **vs the plain CNN:**
  - PSNR: +0.13 dB [0.07, 0.19]
  - CER: −0.13 points [−0.26, 0.00]
  - Number accuracy: −0.08 points [−0.61, +0.44]

  In practice the two are tied.

**Main findings**

1. Predicting a correction beats redrawing the page (residual > baseline in every seed).
2. The original 4× downsampling erases thin strokes.
3. A full-resolution bypass fixes restoration but makes the VAE ignore its latent (posterior collapse).
4. A high-resolution latent with dilated full-resolution layers fixes both: it restores as well as a CNN while the latent stays in use.
5. Uncertainty from sampling the VAE is **not** reliable. No model passed the calibration test. The sampled spread of `hires_lat8` is far smaller than its real errors. `hires_het` came closest: its uncertainty bands contained the true value for 76% of the wrong pixels, but the bands were too wide overall.

Severe blur remains hard: about 17% CER for every strong model. On mildly degraded pages, restoration slightly increases OCR errors (0.04% vs 0.01%).

## The app

[app.py](app.py) is a Streamlit app that restores an uploaded page with three models side by side:

- **Best VAE (`hires_lat8`):** the notebook 05 winner, loaded from `results/final_v1/export_winner/`.
- **Baseline VAE and Residual VAE:** the original models from notebook 01, loaded from `results/<run>/export/`.

You can compare the four versions (original plus three restorations), view any page full-size, zoom into the same region in all of them, run OCR on each, and download images and text. Uploads are up to 12 megapixels, run on CPU, and never train the models. If the winner export is missing, the app falls back to the two original models. [docrestore_runtime.py](docrestore_runtime.py) loads the exports, decodes images, runs tiled inference and OCR.

**Deploying to Streamlit Community Cloud.** The repository is ready to deploy:

- `requirements.txt` lists only the app's packages, with CPU-only PyTorch.
- `packages.txt` installs Tesseract.
- The model files (about 100 KB) are committed.

To deploy:

1. On share.streamlit.io, create an app from this repository.
2. Choose branch `main` and main file `app.py`.
3. Under advanced settings, choose Python 3.11.

The sample pages derived from the Kaggle dataset are not committed. In the hosted app, visitors therefore upload their own page.

## Run it yourself

**Environment.** This was tested with Python 3.11.6 on macOS (Apple silicon) and Tesseract 5.5.4.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt   # notebooks, app and tests
brew install tesseract                                    # OCR engine (needs the 'eng' language)
```

**App:**

```bash
.venv/bin/python -m streamlit run app.py
```

**Notebooks.** Put the Kaggle *Denoising Dirty Documents* data in `data/raw/train`, `data/raw/train_cleaned` and `data/raw/test`, then run:

- `notebooks/01_docrestore_final.ipynb`: the original two-model study, which creates the baseline and residual exports.
- `notebooks/05_final.ipynb`: the complete pipeline.
  - **Steps:** data audit and split, all 14 models × 3 seeds, latent test, winner selection, OCR and holdout benchmarks, uncertainty, export, summary.
  - **`REUSE_CHECKPOINTS = True`:** reuses matching trained checkpoints from earlier local runs.
  - **`SMOKE_ONLY = True`:** a quick one-epoch pipeline check whose numbers mean nothing.
  - **Run time:** training everything from scratch takes about 3 hours on an Apple-silicon laptop.

**Tests** (35 in total; they need the local data, the export folders and Tesseract):

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## Repository layout

Items marked *(local)* are not in Git: they are created when you run the notebooks, or you supply them yourself (the Kaggle data).

```text
DocRestore/
├── app.py                          # Streamlit app: restore, compare, zoom, OCR, download
├── docrestore_runtime.py           # Loads exports, decodes images, tiled inference, OCR
├── requirements.txt                # App-only dependencies (Streamlit Cloud, CPU-only PyTorch)
├── requirements-dev.txt            # Full environment: notebooks, app and tests
├── packages.txt                    # System packages for Streamlit Cloud (Tesseract + English)
├── README.md                       # This file
│
├── docs/
│   ├── REPORT.md                   # Full technical report
│   └── architecture_vae_vs_residual_vae.png   # Diagram of the two original VAEs
│
├── notebooks/
│   ├── 01_docrestore_final.ipynb   # Stage 1: baseline vs residual VAE; exports both for the app
│   └── 05_final.ipynb              # Stages 2–5: all 14 models, every experiment, winner export
│
├── data/
│   ├── splits.json                 # Duplicate-aware train / validation / test split
│   ├── manifests/
│   │   ├── pages.csv               # Audit of the 144 paired pages (sizes, hashes, groups)
│   │   └── degradations.csv        # Fixed degradation settings for validation/test pages
│   ├── raw/                        # (local) Kaggle data: train/, train_cleaned/, test/
│   └── synthetic/                  # (local) Generated OCR pages and transcripts from notebook 01
│
├── results/
│   ├── final_v1/                   # Notebook 05 run
│   │   ├── export_winner/          # Winning VAE (hires_lat8), loaded by the app
│   │   │   ├── winner_vae.pt          # weights + config + metadata
│   │   │   ├── docrestore_winner.py   # model code for all 14 models + tiled inference
│   │   │   └── README.txt             # loading instructions
│   │   ├── summary.txt             # Auto-generated run summary (shown in the app)
│   │   ├── *.csv, config.json      # (local) metrics: validation, latent test, OCR, holdout, uncertainty
│   │   ├── *_seed*.pt              # (local) checkpoints trained in this run
│   │   └── figures/                # (local) comparison, uncertainty and training-curve figures
│   ├── phase3_20261126_184358_503503/
│   │   └── export/                 # Original baseline + residual VAEs (notebook 01), loaded by the app
│   │       ├── baseline_vae.pt
│   │       ├── residual_vae.pt
│   │       ├── docrestore_model.py
│   │       ├── docrestore_inference.py
│   │       └── README.txt
│   └── ablation_v1/, hybrid_v1/, hybrid_pilot/   # (local) checkpoint cache reused by notebook 05
│
└── tests/
    ├── test_runtime.py             # 18 tests: exports, inference, image decoding, OCR, winner
    └── test_app.py                 # 17 tests: full Streamlit app flow
```

| Path | Contents |
|---|---|
| `app.py`, `docrestore_runtime.py` | Streamlit app and its loading, inference and OCR helpers |
| `notebooks/01_docrestore_final.ipynb` | Stage 1: baseline vs residual VAE (single seed), with exports for the app |
| `notebooks/05_final.ipynb` | Stages 2–5 in one self-contained notebook: every model, every experiment, winner export |
| `docs/REPORT.md` | Full technical report |
| `docs/architecture_vae_vs_residual_vae.png` | Diagram of the two original VAEs |
| `data/splits.json`, `data/manifests/` | Saved duplicate-aware split and data audit (the images themselves are not in Git) |
| `results/final_v1/export_winner/` | Winning VAE: weights, model code, README |
| `results/final_v1/summary.txt` | Auto-generated summary of the notebook 05 run (shown in the app) |
| `results/phase3_20261126_184358_503503/export/` | Original baseline and residual VAE exports |
| `tests/` | Runtime and app tests |
| `requirements.txt` / `requirements-dev.txt` / `packages.txt` | App-only (Streamlit Cloud) / full environment / system packages |

Notebooks 02–04 were exploratory: the ablation, the hybrids and the heteroscedastic VAE. Their code and experiments are all reproduced in notebook 05, so they were removed; they remain in the git history. Other `results/` folders, raw data and generated pages stay local.

## Limitations

- The holdout pages are generated, not real scans. Their fonts overlap with the development pages.
- The Kaggle data has only 36 distinct clean pages and two reused text passages. The split keeps duplicates together, but similar layouts still appear in more than one partition. The validation split was used to choose designs.
- Bootstrap intervals cover page-to-page variation, not training-seed variation (seeds are averaged first).
- The winner's sampled uncertainty should not be shown as a reliability measure.
- Restoration and OCR can change letters and numbers. Check important content against the original.
