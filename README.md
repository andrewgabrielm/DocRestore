# DocRestore

**Cleaning up blurry, noisy or stained document images with AI, and checking that the text becomes easier to read.**

## The idea in one minute

Scanned or photographed pages are often blurry, speckled with noise or marked with stains. That makes them hard to read, for people and for OCR software (programs that turn a picture of text into real text).

DocRestore trains small neural networks to look at a damaged page and produce a clean one. The networks used are called **variational autoencoders (VAEs)**.

The project compared 14 different designs and kept the best one. Here is how the best one does on 30 new test pages, compared with the first design the project started from:

| | First design (Residual VAE) | **Final model** |
|---|---:|---:|
| Sharpness of the image (PSNR, higher is better) | 25.8 dB | **29.0 dB** |
| Letters OCR reads wrongly | 6.4% | **4.5%** |
| Numbers OCR reads correctly | 81.8% | **86.7%** |

You can try it yourself in the [Streamlit app](#7-the-app): upload a page and see the original and three restored versions side by side.

> 📄 **Want the full details?** The [technical report (docs/REPORT.md)](docs/REPORT.md) covers the data, every model's layers, all evaluation methods, every result table (including the negative ones), the export, the app and the tests. This README is the short version.

## Contents

1. [Terms explained simply](#1-terms-explained-simply)
2. [How a VAE restores a page](#2-how-a-vae-restores-a-page)
3. [How the project developed](#3-how-the-project-developed)
4. [The four main models](#4-the-four-main-models)
5. [How the final model was chosen](#5-how-the-final-model-was-chosen)
6. [Results](#6-results)
7. [The app](#7-the-app)
8. [Run it yourself](#8-run-it-yourself)
9. [What we learned](#9-what-we-learned)
10. [Project structure](#10-project-structure)
11. [Limitations](#11-limitations)

**Where to go deeper:** [data and split](docs/REPORT.md#3-data) · [training setup](docs/REPORT.md#4-shared-pipeline) · [every model's layers](docs/REPORT.md#5-models) · [evaluation methods](docs/REPORT.md#6-evaluation-methods) · [all results](docs/REPORT.md#7-results) · [uncertainty](docs/REPORT.md#8-uncertainty) · [export, app and deployment](docs/REPORT.md#9-export-app-and-deployment) · [tests](docs/REPORT.md#10-testing) · [limitations](docs/REPORT.md#12-limitations)

## 1. Terms explained simply

| Term | In plain words |
|---|---|
| **Neural network** | A program that learns a task from examples instead of following hand-written rules. |
| **VAE** | A neural network built from two halves. The *encoder* squeezes the input into a short summary; the *decoder* rebuilds an output from that summary. |
| **Latent code (`z`)** | The short summary in the middle of the VAE. The decoder only sees this, not the original picture. |
| **Patch** | A 128 × 128 pixel square cut from a page. The models work on patches, then the results are stitched into a full page. |
| **Residual** | Instead of redrawing the page, the model predicts a *correction* (what to fix) and adds it to the original. |
| **Posterior collapse** | A VAE failure: the decoder learns to ignore the summary `z`. The model still works, but it is no longer really using the VAE idea. |
| **Latent swap test** | The project's check for that failure. Give a patch the summary from a different page. If the result barely changes (ratio under 1.10), the summary is being ignored. |
| **PSNR** | How close the restored page is to the perfect clean page, in decibels. Higher is better. |
| **Gradient MAE** | The error on edges and strokes. Lower is better. This was the main score for choosing models. |
| **OCR** | Software that reads text from an image. Here, Tesseract. |
| **CER / WER** | The share of characters / words OCR gets wrong. Lower is better. |
| **Number accuracy** | The share of numbers on the page that OCR reads exactly. |

## 2. How a VAE restores a page

Think of it as a messenger game:

1. **The encoder** looks at a blurry patch and writes a short summary of it (the latent code `z`).
2. **The decoder** only gets that summary, and has to produce the clean patch.
3. **Training:** the model sees thousands of damaged patches paired with their clean versions. It is rewarded for matching the clean one (the *MSE* term) and for keeping its summaries tidy (the *KL* term).

Two things decide how good the result is:

- **How much the summary loses.** If the summary is too small, thin strokes (like the bar of an `e`) disappear. The original models shrank each patch 4× and lost strokes.
- **Whether the decoder really uses the summary.** If the decoder gets a shortcut to the picture, it can ignore the summary entirely (posterior collapse).

The final model fixes both: it has a larger, sharper summary and no shortcut around it.

## 3. How the project developed

Each step answered a problem found in the previous one.

| Step | Question | What we found |
|---|---|---|
| **1. Two simple VAEs** ([notebook 01](notebooks/01_docrestore_final.ipynb)) | Is it better to predict a correction than to redraw the page? | **Yes.** The residual VAE beat the baseline at the same size. But both lost thin strokes (`e` became `c`). |
| **2. Finding the cause** | Why are strokes lost? | The 4× shrinking. Adding a sharp side-path fixed strokes, but the VAE then ignored its summary in all 18 runs (posterior collapse). |
| **3. Fixing both problems** | Can a VAE keep strokes and use its summary? | **Yes:** the high-resolution VAE shrinks only once and has no side-path. A conditional VAE and a regularised version were also tried and did not work as well. |
| **4. Adding "how unsure am I?"** | Can the model flag pixels it is unsure about? | The heteroscedastic VAE adds an uncertainty output. It was the most informative, but its restorations got worse. |
| **5. Final comparison** ([notebook 05](notebooks/05_final.ipynb)) | Which VAE is best, fairly measured? | All 14 designs were trained 3 times each. A rule fixed beforehand chose the winner, which was tested on fresh pages and put into the app. |

All code for steps 2–5 is in one notebook: [notebooks/05_final.ipynb](notebooks/05_final.ipynb).

## 4. The four main models

![The four main VAEs: baseline, residual, high-resolution and heteroscedastic](docs/architecture_comparison.png)

Orange bold text in the diagram marks what changed from the row above.

**1. Baseline VAE.** The encoder shrinks the patch twice (128 → 64 → 32 pixels) into a small summary, and the decoder redraws the whole patch from it. Thin strokes do not survive the shrinking.

**2. Residual VAE.** It has exactly the same layers. The only change is the green shortcut: the decoder now predicts a *correction* that is added to the original patch. The model has the same size, but works better because it only describes what to change.

**3. High-resolution VAE (the final model).** It keeps the shortcut from model 2 and changes the middle:
- **Shrinks once instead of twice.** The summary has 8 × 64 × 64 values, instead of 4 × 32 × 32. It can carry stroke detail.
- **Adds "sharp" layers** at full resolution, before shrinking and after growing again, so each pixel can look at its surroundings.
- **Has no extra path around the summary.** Every correction must come through `z`, so the summary stays in use.

**4. Heteroscedastic VAE.** It is model 3 with a second output: for every pixel, how unsure the model is (the red *variance map*). It is trained with a different loss that rewards honest doubt. The catch: the model can excuse hard pixels by saying "I'm unsure" instead of fixing them, so its restorations are worse than model 3's.

| | 1 Baseline | 2 Residual | **3 High-res (final)** | 4 Heteroscedastic |
|---|---|---|---|---|
| Output | redrawn page | input + correction | input + correction | input + correction **+ variance map** |
| Shrinks | 2 times (128 → 32) | 2 times | **1 time (128 → 64)** | 1 time |
| Summary `z` size | 4 × 32 × 32 | 4 × 32 × 32 | **8 × 64 × 64** | 8 × 64 × 64 |
| Sharp full-resolution layers | none | none | **4** | 4 |
| Parameters (the model's size) | 6,361 | 6,361 | 9,601 | 9,746 |
| Uses its summary? (swap ratio, 1.10+ means yes) | yes (4.65) | yes (2.44) | **yes (5.25)** | yes (1.74) |
| Edge error on validation pages ↓ | 0.0584 | 0.0522 | **0.0408** | 0.0542 |

**Other designs that were tried** (details in [the report](docs/REPORT.md#5-models)):

| Design | What it is | Outcome |
|---|---|---|
| Plain CNN | Not a VAE: a simple network with no summary | As good as the final model. A real VAE costs nothing in quality. |
| Detail VAEs (6 versions) | Residual VAE plus a sharp side-path | Good pictures, but the summary was **ignored** |
| Free-bits VAE | Detail VAE with tricks to force use of the summary | Summary used only weakly; worse results |
| Conditional VAE | Sees the clean page while training | Good pictures, but the summary was ignored at test time |

## 5. How the final model was chosen

The rule was written down before any results were seen:

1. **It has to be a real VAE:** the latent swap ratio must be at least 1.10 for all three training runs.
   - **Passed:** the high-resolution VAE (two sizes), the free-bits VAE, the residual VAE, the heteroscedastic VAE, the baseline VAE.
   - **Failed:** all six detail VAEs and the conditional VAE.
2. **Of those, the lowest edge error on the validation pages wins.** The high-resolution VAE scored 0.0408; the next best was 0.0414.

The best of its three training runs was exported. The plain CNN scored 0.0410 but is not a VAE, so it could not win.

## 6. Results

The final test used **30 newly generated invoice-style pages**, each with a known correct text. They were damaged in four ways: mild, moderate and severe blur plus noise, and **stains** (never seen in training). These pages were used once, after the winner was fixed. Model scores are averages over 3 training runs. OCR was done with Tesseract.

| Method | PSNR (dB) ↑ | SSIM ↑ | Letters wrong ↓ | Words wrong ↓ | Numbers right ↑ |
|---|---:|---:|---:|---:|---:|
| Damaged page, untouched | 19.59 | 0.714 | 14.7% | 24.7% | 75.2% |
| Classic background removal | 23.82 | 0.923 | 8.6% | 19.2% | 80.0% |
| Baseline VAE | 24.62 | 0.943 | 7.0% | 17.9% | 81.5% |
| Residual VAE | 25.82 | 0.963 | 6.4% | 16.8% | 81.8% |
| Heteroscedastic VAE | 24.16 | 0.936 | 7.9% | 17.9% | 80.8% |
| Plain CNN (not a VAE) | 28.84 | 0.974 | 4.7% | 12.9% | 86.8% |
| Conditional VAE (ignores its summary) | 29.22 | 0.975 | 4.4% | 11.9% | 87.2% |
| **High-resolution VAE (final)** | **28.97** | **0.979** | **4.5%** | **12.7%** | **86.7%** |

**How sure are we?** The ranges below are 95% confidence intervals, found by re-drawing the 30 pages many times. A range that does not include zero means the difference is real.

- **Final model vs the residual VAE:** clearly better.
  - Image sharpness (PSNR): **+3.14 dB** (range 2.97 to 3.32)
  - Letters read wrongly: **1.9 points fewer** (range 1.4 to 2.3 fewer)
  - Numbers read correctly: **+4.9 points** (range 3.7 to 6.2)
- **Final model vs the plain CNN:** a tie, so it costs nothing in quality to use a real VAE.

**Where it still struggles:** heavy blur. Even the best models misread about 17% of letters on severely blurred pages.

## 7. The app

[app.py](app.py) is a Streamlit web app (helpers: [docrestore_runtime.py](docrestore_runtime.py)). Upload a page and it restores it with three models: the **final model** and the two original VAEs.

What you can do:
- Compare the original and three restorations side by side.
- View any version full-size, or zoom into the same spot in all of them.
- Run OCR on each version and download the images and text.

Uploads can be up to 12 megapixels. It runs on a normal CPU, and uploads are never used to train the models. If the final model's file is missing, the app uses only the two originals.

**Put it online (Streamlit Community Cloud).** The repository is ready:
- `requirements.txt` lists the small set of packages the app needs.
- `packages.txt` installs the OCR program.
- The model files (about 100 KB) are included.

Steps:
1. Go to share.streamlit.io and create an app from this repository.
2. Choose branch `main` and main file `app.py`.
3. Under advanced settings, choose Python 3.11.

The sample pages from the Kaggle dataset are not in the repository, so visitors upload their own page.

## 8. Run it yourself

**Setup** (tested with Python 3.11.6 on a Mac with Apple silicon, and Tesseract 5.5.4):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt   # notebooks, app and tests
brew install tesseract                                    # OCR program (needs English)
```

**Start the app:**

```bash
.venv/bin/python -m streamlit run app.py
```

**Run the notebooks.** First put the Kaggle *Denoising Dirty Documents* data in `data/raw/train`, `data/raw/train_cleaned` and `data/raw/test`. Then open:

- **`notebooks/01_docrestore_final.ipynb`:** step 1, baseline vs residual. It creates the two original models used by the app.
- **`notebooks/05_final.ipynb`:** steps 2–5, the whole comparison.
  - **It runs:** data checks and split, all 14 designs × 3 runs, the latent swap test, winner selection, OCR and test-page benchmarks, uncertainty tests, export and a summary.
  - **`REUSE_CHECKPOINTS = True`:** reuses saved models from earlier runs.
  - **`SMOKE_ONLY = True`:** a quick one-epoch check that the code runs. Its numbers mean nothing.
  - **Time:** about 3 hours from scratch on an Apple-silicon laptop.

**Run the tests** (35 tests; they need the local data, the model files and Tesseract):

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## 9. What we learned

1. **Predict the correction, not the whole page.** The residual VAE beat the baseline in every run.
2. **Shrinking too much erases text.** The original 4× shrink lost thin strokes.
3. **A shortcut around the summary breaks the VAE.** A sharp side-path fixed the strokes, but the model then ignored `z`. Good-looking results can hide this, which is why the latent swap test is needed.
4. **A big, sharp summary fixes both problems.** The final model matches a plain CNN while still really using `z`.
5. **The VAE's randomness is not yet a trustworthy "confidence" signal.**
   - **Final model:** the spread of its random outputs is far smaller than its real mistakes.
   - **Heteroscedastic VAE:** it flagged 76% of the wrong pixels, but its doubt was too broad to count as calibrated.

On lightly damaged pages, OCR is already almost perfect, and restoration adds a few errors (0.01% → 0.04%).

## 10. Project structure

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
│   ├── DocRestore_Report.docx      # The same report as a Word document (with figures)
│   ├── architecture_comparison.png # Diagram: baseline, residual, final and heteroscedastic VAE
│   └── architecture_vae_vs_residual_vae.png   # Illustration of the two original VAEs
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
| `docs/DocRestore_Report.docx` | Word version of the technical report in college project-report format (about 39 pages: title page, abstract, contents, lists of figures and tables, numbered chapters, references) |
| `docs/architecture_comparison.png` | Diagram comparing the baseline, residual, final and heteroscedastic VAEs |
| `docs/architecture_vae_vs_residual_vae.png` | Illustration of the two original VAEs |
| `data/splits.json`, `data/manifests/` | Saved duplicate-aware split and data audit (the images themselves are not in Git) |
| `results/final_v1/export_winner/` | Winning VAE: weights, model code, README |
| `results/final_v1/summary.txt` | Auto-generated summary of the notebook 05 run (shown in the app) |
| `results/phase3_20261126_184358_503503/export/` | Original baseline and residual VAE exports |
| `tests/` | Runtime and app tests |
| `requirements.txt` / `requirements-dev.txt` / `packages.txt` | App-only (Streamlit Cloud) / full environment / system packages |

Notebooks 02–04 were exploratory: the ablation, the hybrids and the heteroscedastic VAE. Their code and experiments are all reproduced in notebook 05, so they were removed; they remain in the git history. Other `results/` folders, raw data and generated pages stay local.

## 11. Limitations

- The holdout pages are generated, not real scans. Their fonts overlap with the development pages.
- The Kaggle data has only 36 distinct clean pages and two reused text passages. The split keeps duplicates together, but similar layouts still appear in more than one partition. The validation split was used to choose designs.
- Bootstrap intervals cover page-to-page variation, not training-seed variation (seeds are averaged first).
- The winner's sampled uncertainty should not be shown as a reliability measure.
- Restoration and OCR can change letters and numbers. Check important content against the original.
