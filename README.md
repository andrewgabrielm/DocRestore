# DocRestore

**Status: the complete local pipeline is implemented and the full training run is in progress.** Final model results, export checks and app verification will be recorded after execution finishes. The project does not assume that the residual model will win.

DocRestore compares two small neural networks that clean printed document images. The baseline VAE reconstructs the whole image. The residual VAE starts with the degraded input and predicts a correction. Everything else—the architecture, parameter count, training data, optimizer and loss—is shared, so the comparison focuses on that one change.

The main explanation and visual demonstration are in [notebooks/01_docrestore.ipynb](notebooks/01_docrestore.ipynb). Code comments and notebook Markdown explain each stage in plain language. [plan.md](plan.md) records the original plan and implementation decisions.

## Start here

From the project folder, launch Jupyter with the existing local environment:

```bash
.venv/bin/jupyter lab
```

Open `notebooks/01_docrestore.ipynb`, choose **Python (DocRestore)**, and run the cells in order. By default, the notebook loads existing prepared data, trained checkpoints and saved results. It does not start another long training run just because you select **Run All**. When results are not available yet, it tells you what remains to run.

The notebook's training switch is `RUN_FULL_TRAINING = False`. Change it to `True` only when you intentionally want to run the full experiment. The command-line workflow below provides the same stages without Jupyter.

To open the local demo after the selected checkpoints and app checks are ready:

```bash
.venv/bin/streamlit run app.py
```

The demo accepts PNG and JPG images, shows the original and both restorations, runs English OCR, and offers restored PNG/text downloads. It uses saved weights and never trains on an upload. Restoration can change letters or numbers; verify important text against the original.

## What the notebook shows

1. **Environment:** installed versions, device selection, random seeds and a clean-image OCR check.
2. **Data audit:** matched dirty/clean images, native text crops, alignment checks and repeated source content.
3. **Preprocessing:** matching 128 × 128 crops and a check that overlapping tiles reconstruct a whole page without missing pixels.
4. **Models:** the same VAE with either whole-image or residual reconstruction; both have 6,361 trainable parameters.
5. **Training:** matched runs for both models, with checkpoints selected using validation pages only.
6. **Visual proof:** a complete held-out validation page, close-up text, the predicted correction and OCR output.
7. **Benchmarks:** image fidelity on held-out Kaggle layouts, plus OCR accuracy on separately authored synthetic documents.
8. **Export:** fresh checkpoint loading, numerical agreement and CPU inference checks.

The app is built around those exported models rather than a second model implementation.

## Important dataset limitation

The downloaded Kaggle files contain 144 paired images and 72 competition images without clean targets. All paired images decode and have matching native dimensions; none were excluded. The clean targets contain only **36 distinct images, each repeated four times**, and the layouts reuse just **two text passages**.

That finding makes a three-way split with completely separate source passages impossible. The original strict split decision is preserved in `data/splits_strict.json`, where it remains marked blocked.

To complete a useful proof of concept with the supplied data, the active `data/splits.json` uses a clearly labeled **exploratory layout split**:

| Partition | Paired images | Distinct clean-image groups |
|---|---:|---:|
| Train | 100 | 25 |
| Validation | 20 | 5 |
| Test | 24 | 6 |

All four copies of an identical clean target stay together. Exact duplicate targets therefore do not cross partitions. The same two passages and similar layouts can still occur across partitions. Results demonstrate performance on these held-out layouts; they do **not** establish generalization to unseen document content. More independent real documents would be needed for that stronger claim.

Raw data stays unchanged at:

```text
data/denoising-dirty-documents/raw/
├── train/
├── train_cleaned/
└── test/
```

The 72 competition images are qualitative examples only. They are not used for supervised metrics, training or checkpoint selection.

## How preprocessing works

Images are converted to grayscale float32 values from 0 to 1, where 0 is black and 1 is white. Whole pages are not resized to a tiny square. Training takes aligned 128 × 128 dirty/clean crops from each native page, using the same coordinates and white padding for each image.

Each page receives one deterministic degradation choice per epoch. With equal crops per page, the proposed training mix is 50% supplied degradation, 27% synthetic blur plus noise, 9% blur only, 9% noise only and 5% clean input in expectation. Individual epochs can differ from those percentages. Page-level degradation avoids artificial blur boundaries at crop edges.

The sampler requests background crops for about 20% of samples, but the audited Kaggle pages are densely printed. The initial 128-pixel crop audit found **no nearly blank patches**, even after background search attempts. The notebook shows the actual foreground fractions rather than claiming a background mix that the data cannot supply.

Full-page inference uses overlapping 128 × 128 tiles with stride 96. Predictions in the overlap are averaged, then the result is cropped back to the original dimensions. Tests include odd-sized images and images smaller than one tile.

Fixed mild, moderate and severe blur/noise recipes are saved before evaluation. The same recipes are used for both models. Multiple variants of one source are related observations, not extra independent documents.

## Independent OCR test documents

The project generates **30 synthetic test documents** with exact authored English transcripts. They include reports, invoices, quantities, dates and punctuation in several local fonts. They are 768 × 1024 pages with text checked to fit within the page boundaries. These documents never enter VAE training.

Three additional synthetic sources are labeled validation-only and can be used to check the fixed OCR settings. They are excluded from the 30-source test benchmark. Every source has a clean image and fixed mild, moderate and severe variants. Saved assets are reused after hash checks; rerunning preparation does not replace the benchmark.

The transcript is the text used to draw the page, not text guessed by OCR. Clean-image OCR is a reference measurement and may still contain errors.

## Run the experiment

The default full run trains both models for 40 epochs at each of seeds 42, 43 and 44, evaluates the selected checkpoints, and verifies exports:

```bash
.venv/bin/python -m src.experiment --stage all
```

This is a substantial run. Device selection prefers MPS on a compatible Mac, then CUDA, then CPU. Fixed seeds make data and initialization repeatable; MPS results need not be bitwise identical.

Each stage can also be run separately:

```bash
.venv/bin/python -m src.experiment --stage prepare
.venv/bin/python -m src.experiment --stage train
.venv/bin/python -m src.experiment --stage benchmark
.venv/bin/python -m src.experiment --stage verify
```

| Stage | What it does |
|---|---|
| `prepare` | Reuses the audit, freezes the exploratory split, verifies/generates independent OCR assets and shows patch/tile checks |
| `train` | Trains matched models, saves validation-selected checkpoints and the visual proof of concept |
| `benchmark` | Loads existing trained models and measures the locked image/OCR test sets |
| `verify` | Reloads exported models and checks numerical agreement and CPU full-page inference |
| `all` | Runs the stages in order and adds a fresh-process CPU reload check |

Use a new run name for a different training budget, instead of modifying a completed experiment:

```bash
.venv/bin/python -m src.experiment --stage train --epochs 10 --seeds 42 --run-name pilot_10
```

Use the same `--run-name` and `--seeds` when benchmarking that run. Individual run artifacts stay under `results/runs/<run-name>/seed_<seed>/`. Completed model runs are reused. A changed configuration under an existing run name is refused. Selected deployment weights in `checkpoints/` identify the currently exported run in their metadata.

For CPU-only execution:

```bash
.venv/bin/python -m src.experiment --stage all --cpu
```

For CPU reload checks on existing exports:

```bash
.venv/bin/python -m src.experiment --stage verify --cpu
```

## Understand the results

**Image metrics** compare restoration with the paired clean target. Gradient MAE measures changes in local strokes and edges; lower is better. PSNR and SSIM measure pixel/structural fidelity; higher is better. Text-pixel F1 measures dark-pixel overlap. It is not OCR accuracy.

**OCR metrics** compare extracted text with the authored synthetic transcript. Character error rate (CER) counts character insertions, deletions and substitutions; word error rate (WER) does the same for words. Lower is better. Aggregate error rates use total edits divided by total reference length, so short pages do not receive disproportionate weight.

Kaggle targets have no verified transcripts, so the project does not claim Kaggle OCR CER. Arbitrary uploads also have no reference image or transcript: the app shows restorations, OCR and processing time, not invented PSNR, SSIM or CER. OCR confidence, if available, is not labeled accuracy.

The checkpoint selection metric is full-page validation gradient MAE, applied equally to both models. The loss is mean pixel MSE plus `0.001 × mean KL divergence`. The KL term regularizes the VAE's latent representation. It is logged separately so its scale is visible. No attention, GAN, gradient loss or foreground-weighted objective is added.

A metric gain does not guarantee clearer text. Inspect the full-page images, zoomed strokes and OCR errors together. Signed correction maps show what the residual model changed. Latent shuffling checks whether changing the encoded representation changes reconstruction while holding the input fixed; it is evidence of latent dependence, not proof that every latent element is useful.

## Saved files

| Path | Contents |
|---|---|
| `notebooks/01_docrestore.ipynb` | Main walkthrough, code and visible outputs |
| `src/model.py` | One shared VAE class for training and deployment |
| `src/inference.py` | Checkpoint loading, grayscale conversion, tiling/stitching, restoration and OCR |
| `data/manifests/` | Audited paths/hashes, source reviews, fixed degradations, patch rules and OCR manifest |
| `data/splits_strict.json` | Preserved strict source-disjoint infeasibility |
| `data/splits.json` | Frozen exploratory 100/20/24 layout split |
| `data/synthetic/` | Independent authored OCR pages, variants and transcripts |
| `results/runs/` | Individual seed/model histories, selected checkpoints and benchmark records |
| `results/training_history.csv` | Combined actual training history |
| `results/proof_of_concept.json` | Validation example, figures and OCR evidence |
| `results/metrics.csv` | Per-page image metrics |
| `results/ocr_metrics.csv` | Per-source OCR metrics and extracted text |
| `results/benchmark_summary.json` | Run scope, device, seeds, counts and result figure paths |
| `results/reload_checks.json` | Export/reload and CPU inference checks |
| `results/figures/` | Audit, training, page/crop, correction and metric figures |
| `checkpoints/baseline_vae.pt` | Selected baseline state dictionary and preprocessing metadata |
| `checkpoints/residual_vae.pt` | Selected residual state dictionary and preprocessing metadata |
| `app.py` | Local Streamlit upload/comparison/OCR/download interface |

Files from the current full run appear as their stages finish. The status at the top of this README distinguishes implementation from completed execution. No benchmark values are invented while training is in progress.

Small reproducibility manifests are intentionally allowed by `.gitignore`. Raw images, generated image assets, large checkpoints, local results and `.venv` stay excluded. Frozen data/split artifacts reject silent changes. Preserve earlier experiment folders and explicitly version new datasets rather than resplitting for better scores.

## Environment setup

The current installation uses Python 3.11.6 on macOS arm64. Dependencies are pinned in `requirements.txt` after testing. Reuse `.venv`; create it only if absent:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Tesseract is a separate executable from the `pytesseract` Python wrapper. On macOS, install it if missing:

```bash
brew install tesseract
tesseract --version
tesseract --list-langs
```

The language list must include `eng`. The experiment uses English OCR with fixed `--psm 3` settings for every method. Tesseract 5.5.4 and English language data were verified locally.

Register the project-local notebook kernel and launch Jupyter from this environment:

```bash
.venv/bin/python -m ipykernel install --prefix "$PWD/.venv" --name docrestore --display-name "Python (DocRestore)"
.venv/bin/jupyter lab
```

The kernel is registered inside `.venv`, rather than the user's global Jupyter directory. Project paths work from the root or `notebooks/`. To locate another existing raw dataset directory, set `DOCRESTORE_DATA_ROOT` to the parent containing `train/`, `train_cleaned/` and `test/`. New data still needs an explicit audit and source review; it is not substituted silently. Kaggle login/rules and manual download remain the user's responsibility if raw data is missing. Do not commit credentials.

Environment checks can be repeated without training:

```bash
.venv/bin/python -m src.environment
```

## Checks

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m pip check
```

The tests use temporary fixture images for failure cases. They cover split leakage and immutability, deterministic paired crops/degradations, native padding and tile coverage, model parameter/shape/gradient contracts, checkpoint loading, authored transcript integrity and error-rate calculations. Temporary fixture images are not substituted into the experiment dataset.

The MVP handles English printed PNG/JPG images. PDF, handwriting, recovery of fully erased text and hosted deployment are outside the current scope. The local app needs the exported checkpoints and Tesseract; it does not need a running training notebook.
