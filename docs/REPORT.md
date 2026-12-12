# DocRestore: technical report

> This is the detailed companion to the [README](../README.md), which gives a short, plain-language overview, a glossary and setup steps. Start there if you are new to the project.

**In brief.** DocRestore restores degraded document images with variational autoencoders (VAEs). Fourteen designs were compared under one protocol. The winner, a high-resolution-latent VAE (`hires_lat8`, 9,601 parameters), restores as well as a plain CNN while its latent code stays in use. On 30 fresh test pages it improves on the project's original residual VAE by +3.1 dB PSNR, 1.9 points fewer OCR character errors and 4.9 points more numbers read correctly.

This report describes everything done in the DocRestore project:

- the data and how it was split
- the training and evaluation pipeline
- every model that was tried and why
- how the final model was chosen
- all results, including negative ones
- the exported model, the app and its deployment
- the project's limits

The layout of the repository is in the README's [project structure](../README.md#10-project-structure) section.

Unless stated otherwise, numbers come from the saved run of [`notebooks/05_final.ipynb`](../notebooks/05_final.ipynb) (`results/final_v1`). The original two-model study is in [`notebooks/01_docrestore_final.ipynb`](../notebooks/01_docrestore_final.ipynb).

**Notation:**

- `y`: the degraded input image.
- `x`: the clean target.
- `x̂`: the restoration.
- `z`: the latent code.
- `μ`, `log σ²`: the encoder's latent mean and log variance.

Pixels are grayscale values in [0, 1]. Tensor shapes are channels × height × width for one 128 × 128 patch.

---

## Contents

1. [Goal and research questions](#1-goal-and-research-questions)
2. [Project history](#2-project-history)
3. [Data](#3-data)
4. [Shared pipeline](#4-shared-pipeline)
5. [Models](#5-models)
6. [Evaluation methods](#6-evaluation-methods)
7. [Results](#7-results)
8. [Uncertainty](#8-uncertainty)
9. [Export, app and deployment](#9-export-app-and-deployment)
10. [Testing](#10-testing)
11. [Reproducibility](#11-reproducibility)
12. [Limitations](#12-limitations)
13. [Conclusions](#13-conclusions)
14. [Related work and references](#14-related-work-and-references)

---

## 1. Goal and research questions

Printed documents become hard to read when they are blurred, noisy, stained or covered in background marks. That also makes OCR (optical character recognition) less reliable. DocRestore takes a degraded grayscale page and produces a cleaner version of the same size. The project has to use a **variational autoencoder**, so every question was asked within that constraint:

1. Does predicting a *correction* to the input work better than redrawing the whole page, at the same model size and training setup?
2. Why do the original VAEs lose thin character strokes, and which architectural change fixes it?
3. Can a VAE restore as well as a plain CNN while still actually using its latent code?
4. Can the VAE's randomness tell us where its restoration is likely to be wrong?

## 2. Project history

| Stage | Where | What happened |
|---|---|---|
| 1 | Notebook 01 | Baseline vs residual VAE, seed 42, exported for the app |
| 2 | Architecture ablation (now in notebook 05) | Plain CNN control and six "detail" VAEs with a full-resolution branch. Stroke loss fixed, but the latent collapsed |
| 3 | VAE hybrids (now in notebook 05) | High-resolution-latent VAE, conditional VAE, free bits + branch dropout |
| 4 | Heteroscedastic VAE (now in notebook 05) | `hires_lat8` with predicted per-pixel variance, for calibrated uncertainty |
| 5 | Notebook 05 | All 14 approaches retrained or reloaded under one protocol, winner selected by a fixed rule, fresh holdout, export, app integration, deployment setup |

Stages 2–4 were first run in separate notebooks (02–04) with helper modules. Notebook 05 re-implements all of their code in one self-contained notebook and repeats their experiments under a single protocol. The separate notebooks were therefore removed in the final cleanup; they remain in the git history.

## 3. Data

### 3.1 Source

The Kaggle *Denoising Dirty Documents* dataset has:

- **144 paired images:** a dirty page and its clean target, 540 px wide and 258 or 420 px tall.
- **72 unpaired competition images:** no clean target, used only for visual checks.

Every pair decodes with matching dimensions. The raw files are kept locally in `data/raw/train`, `data/raw/train_cleaned` and `data/raw/test`. They are not committed, because Kaggle competition data may not be redistributable.

### 3.2 Duplicates and the split

The 144 clean targets contain only **36 distinct images**, each used four times (with different stains), and they reuse two text passages. A random split would put the same page in both training and test.

The notebook therefore groups pages before splitting:

1. Exact duplicates are found by hashing the clean images.
2. Near-duplicates are pages whose thumbnails differ by a mean absolute difference below 0.025.
3. Groups are merged with union-find.
4. Whole groups are assigned to partitions.

The saved split, [`data/splits.json`](../data/splits.json), is reused by every notebook:

| Partition | Pages | Groups | Used for |
|---|---:|---:|---|
| Train | 100 | 14 | Training crops |
| Validation | 24 | 4 | Checkpoint selection, model comparison, latent test |
| Test | 20 | 4 | Notebook 01 benchmark; descriptive only in notebook 05 |

Groups never cross partitions, but similar layouts and the same passages still do. The Kaggle results therefore measure held-out page groups, not unseen document content. That is why notebook 05 adds a freshly generated holdout set (section 6.4).

## 4. Shared pipeline

Every model in notebook 05 uses exactly the same data, crops, optimiser and inference. The only differences are the architecture and, where stated, the loss.

### 4.1 Degradation

Synthetic degradation applies a Gaussian blur and then Gaussian noise:

| Severity | Blur σ (px) | Noise σ |
|---|---|---|
| Mild | 0.5–1.0 | 0.010–0.020 |
| Moderate | 1.0–1.75 | 0.020–0.035 |
| Severe | 1.75–2.5 | 0.035–0.050 |

Validation and test pages are evaluated under four fixed conditions:

- the original Kaggle dirty page
- one mild version
- one moderate version
- one severe version

Each synthetic version is generated from a random seed derived from the page id and severity, so every method sees identical inputs.

### 4.2 Training crops

Each epoch builds a fresh set of 128 × 128 crops. They depend only on `(seed, epoch, page)`, so all models trained with the same seed see identical batches in identical order.

1. Each training page gets one synthetic recipe: a severity, then blur + noise (60%), blur only (20%) or noise only (20%).
2. 24 crop positions are drawn per page. 80% of them are taken where text is present (more than 1% dark pixels).
3. Each crop's input is the Kaggle dirty page (50%), the synthetic version (45%) or the clean page itself (5%). The clean case teaches the model to leave clean content alone.

### 4.3 Optimisation

| Setting | Value |
|---|---|
| Optimiser | Adam, learning rate 0.002 |
| Batch | 32 crops |
| Epochs | 40 |
| Seeds | 42, 43, 44 (notebook 01: 42 only) |
| Checkpoint | Lowest full-page validation gradient MAE, checked at epoch 1, every 5 epochs and at the end |
| Device | Apple MPS (training); CPU (app) |

The original models, the CNN and the detail family use **matched initialisation**: within a seed, the random state is reset after the model is built, so training randomness lines up across models. The baseline and residual VAEs, which have identical parameter shapes, also start from identical weights. Any difference between them is then due to the output rule, not the initialisation.

### 4.4 Loss

Every VAE (except `hires_het` and `cvae`, section 5) minimises:

```
L  = MSE(x̂, x) + β · KL,          β = 0.001
KL = mean over latent elements of  −½ (1 + log σ² − μ² − σ²)
```

Both terms are means, not sums. A β of 0.001 therefore keeps the KL term small compared with typical MSE values of around 0.01. The plain CNN uses MSE only.

During training, `z = μ + σ ⊙ ε` with `ε ~ N(0, I)` (the reparameterisation trick). During inference, `z = μ`, so the output is deterministic.

### 4.5 Full-page inference

The models work on 128 × 128 patches, but pages are larger. Each page is processed as follows:

1. Pad the bottom and right edges with white so that a sliding grid fits exactly.
2. Cut overlapping tiles at stride 96, giving 32 px of overlap.
3. Restore the tiles in batches of 32.
4. Sum the tile outputs and divide by how many tiles cover each pixel, so overlaps are averaged.
5. Crop back to the original size.

A test confirms that tiling and stitching an unchanged image returns it exactly.

## 5. Models

Notebook 05 defines all 14 models in one code block. That same code is shipped with the exported winner, so the app runs exactly the code that was trained.

The figure compares the four main VAEs in simplified form (the README uses the same figure). In each row, orange bold text marks what changed from the row above. It omits exact layer shapes and kernel sizes: those are in the layer diagrams of 5.1, 5.5 and 5.6, which also mark each layer as `[NEW]`, `[CHANGED]` or `[SAME]`:

1. the baseline VAE (5.1)
2. the residual VAE (5.1)
3. the winning high-resolution-latent VAE (5.5)
4. the heteroscedastic VAE (5.6)

![Baseline, residual, high-resolution-latent and heteroscedastic VAE](architecture_comparison.png)

### 5.1 Original VAEs (`baseline`, `residual`): 6,361 parameters each

```
y: 1×128×128
 │ Conv 3×3, stride 2, 1→16, ReLU             16×64×64
 │ Conv 3×3, stride 2, 16→32, ReLU            32×32×32
 ├─ Conv 1×1, 32→4 → μ                         4×32×32
 └─ Conv 1×1, 32→4 → log σ² (clamped to [−10, 10])
z (4×32×32)
 │ ConvTranspose 4×4, stride 2, 4→16, ReLU    16×64×64
 │ ConvTranspose 4×4, stride 2, 16→1           r: 1×128×128
baseline:  x̂ = sigmoid(r)                  (decoder draws the page)
residual:  x̂ = clip(y + tanh(r), 0, 1)     (decoder draws a correction)
```

![Baseline VAE versus residual VAE](architecture_vae_vs_residual_vae.png)

The residual output adds no parameters. The degraded input reaches the output directly, so the decoder only has to describe what to change. The latent has 4,096 values for 16,384 pixels, a **4× bottleneck**. Notebook 01 traced the lost strokes to that bottleneck.

### 5.2 Plain CNN control (`cnn`): 4,945 parameters

```
y → Conv 3×3 (1→16), ReLU → Conv 3×3 dilation 2, ReLU → Conv 3×3 dilation 4, ReLU → Conv 3×3 (16→1) → r
x̂ = clip(y + tanh(r), 0, 1)
```

The CNN has no latent and no downsampling. Dilation widens the view (receptive field 17 × 17 px) without losing resolution. It answers the question of what a model without a VAE achieves at a similar size. It is a reference point, not a candidate.

### 5.3 Detail VAE and its ablation (`detail` family)

The detail VAE is the residual VAE plus a **full-resolution branch**: three 3 × 3 convolutions with dilation 1, 2 and 4 (16 channels), applied directly to `y`. Its output is concatenated with the decoder's output before the last convolution:

```
encoder (as 5.1) → z: 4×32×32 → ConvT → 16×64×64 → ConvT → 8×128×128 ─┐
y → branch (dilated convs) → 16×128×128 ─────────────────────────────────┤ concat → Conv 3×3 → r
x̂ = clip(y + tanh(r), 0, 1)
```

Each variant changes one thing:

| Variant | Change compared with `detail` | Parameters |
|---|---|---:|
| `detail` | – | 13,177 |
| `detail_small` | Narrower layers, matched to the original 6,361 budget | 6,324 |
| `detail_skip` | First encoder feature map fed into the decoder (U-Net-style skip) | 15,225 |
| `detail_lat8` | 8 latent channels instead of 4 | 14,465 |
| `detail_resize` | Nearest-neighbour upsampling + conv instead of transposed conv (avoids checkerboard artefacts) | 11,833 |
| `detail_gate` | Output `y + tanh(r) · sigmoid(g)`: a learned gate can leave regions untouched | 13,394 |

All six restore far better than the original VAEs, and all six **collapse**: the latent is ignored (section 7.2).

The branch sees the full degraded image at full resolution and can produce the whole correction by itself. Encoding anything in `z` costs KL and adds nothing the branch does not already know, because `z` is computed from the same `y`. The optimiser therefore makes the posterior equal to the prior. This is the standard *posterior collapse* that occurs when a VAE decoder can bypass its latent.

### 5.4 Free bits + branch dropout (`detail_fb`): 6,324 parameters

`detail_fb` tries to rescue the collapse-prone design with three standard countermeasures:

- **Free bits:** the KL of each latent channel is not penalised below 0.25.
- **KL warm-up:** β ramps up linearly over the first 10 epochs.
- **Branch dropout:** during training, the branch output is zeroed for 30% of patches, which forces the decoder to rely on `z`.

The latent stays active, but only weakly (swap ratio about 1.2). Restoration and OCR are worse than with the other designs.

### 5.5 High-resolution-latent VAE (`hires_lat4`, `hires_lat8`): the winning design

`hires_lat8` keeps the original residual VAE (5.1) and changes only the encoder and decoder layers. Each layer below is marked relative to the residual VAE:

- **[NEW]:** a layer the residual VAE does not have.
- **[CHANGED]:** a layer that replaces one in the residual VAE.
- **[SAME]:** unchanged.

```
y: 1×128×128
 │ Conv 3×3, 1→16, ReLU                     16×128×128    [NEW]     full-resolution feature layer
 │ Conv 3×3, dilation 2, 16→16, ReLU        16×128×128    [NEW]     full-resolution, dilated (wider context)
 │ Conv 3×3, stride 2, 16→16, ReLU          16×64×64      [CHANGED] the only downsampling step (was 2 steps)
 ├─ Conv 1×1, 16→8 → μ                       8×64×64      [CHANGED] latent 8×64×64 (was 4×32×32)
 └─ Conv 1×1, 16→8 → log σ² (clamped)                     [CHANGED] same, for the log variance
z (8×64×64)
 │ ConvTranspose 4×4, stride 2, 8→16, ReLU  16×128×128    [CHANGED] one upsampling step (was 2)
 │ Conv 3×3, dilation 2, 16→16, ReLU        16×128×128    [NEW]     full-resolution, dilated
 │ Conv 3×3, 16→1                            r: 1×128×128 [CHANGED] output layer is a normal conv (was a ConvTranspose)
x̂ = clip(y + tanh(r), 0, 1)                               [SAME]    residual output: input + correction
```

**What changed, and why**

| | Residual VAE (5.1) | `hires_lat8` | Why |
|---|---|---|---|
| Downsampling | 2 steps (128 → 32) | **1 step (128 → 64)** | Each step halves resolution; two steps erased thin strokes (`e` became `c`) |
| Latent size | 4×32×32 = 4,096 values | **8×64×64 = 32,768 values** | Enough capacity to carry stroke-level detail through `z` |
| Full-resolution layers | none | **2 before downsampling, 2 after upsampling** (one of each pair dilated) | Work on details at full resolution; dilation adds context without downsampling |
| Bypass around the latent | none | **none (deliberately)** | A bypass made the detail VAEs ignore `z` (5.3); without one, every correction must come from `z` |
| Parameters | 6,361 | **9,601** | |

**What stayed the same**, so the comparison is fair:

- the residual output rule `x̂ = clip(y + tanh(r), 0, 1)`
- the loss `MSE + 0.001 · KL`, the reparameterisation in training and `z = μ` at inference
- the data, crops, optimiser, 40 epochs, seeds and checkpoint selection (section 4)
- the tiled full-page inference (patch 128, stride 96)

Because there is no bypass, the latent cannot collapse. A single downsampling step loses far less stroke detail than two, and the dilated layers give each pixel context without further downsampling.

The latent has more values than the patch has pixels, so it is not a compressive bottleneck. The model is correctly described as a *high-resolution-latent VAE*. `hires_lat4` (4 latent channels, 8,441 parameters, exactly one latent value per pixel) is slightly worse.

### 5.6 Heteroscedastic VAE (`hires_het`): 9,746 parameters

`hires_het` is `hires_lat8` whose decoder outputs two maps: the correction and a per-pixel log-variance `log v`, clamped to [−10, 2]. Markers are relative to `hires_lat8` (5.5):

```
y: 1×128×128
 │ Conv 3×3, 1→16, ReLU                     16×128×128    [SAME]
 │ Conv 3×3, dilation 2, 16→16, ReLU        16×128×128    [SAME]
 │ Conv 3×3, stride 2, 16→16, ReLU          16×64×64      [SAME]
 ├─ Conv 1×1, 16→8 → μ                       8×64×64      [SAME]
 └─ Conv 1×1, 16→8 → log σ² (clamped)                     [SAME]
z (8×64×64)
 │ ConvTranspose 4×4, stride 2, 8→16, ReLU  16×128×128    [SAME]
 │ Conv 3×3, dilation 2, 16→16, ReLU        16×128×128    [SAME]
 │ Conv 3×3, 16→2                            2×128×128    [CHANGED] two output channels (was 1)
 ├─ channel 1: r      → x̂ = clip(y + tanh(r), 0, 1)       [SAME]    residual output
 └─ channel 2: log v  → v = exp(clamp(log v, −10, 2))      [NEW]     per-pixel variance map
```

The extra output channel adds 145 parameters (9,601 → 9,746). It is trained with a Gaussian negative log-likelihood instead of MSE:

```
L = ½ · mean( exp(−log v) · (x̂ − x)² + log v ) + β · KL
```

The aim was a model that says how unsure it is about each pixel (aleatoric uncertainty), on top of the spread obtained by sampling `z`. The cost: the likelihood lets the model shrink its loss on hard pixels by predicting a large variance instead of fixing them. Its restorations are much worse than `hires_lat8`'s (validation gradient MAE 0.0542 vs 0.0408), and they vary more between seeds.

### 5.7 Conditional VAE (`cvae`): 10,953 parameters

The conditional VAE uses one encoder in training and another at inference:

```
Training: posterior q(z | y, x)         Inference: prior p(z | y)
  input [y, x]: 2×128×128                 input y: 1×128×128
  Conv s2 → 8, Conv s2 → 16, Conv 1×1      same layout
  → μ_q, log σ²_q: 4×32×32                 → μ_p, log σ²_p: 4×32×32
Shared decoder: z → two ConvT → 8×128×128, concatenated with a dilated CNN branch on y (16×128×128)
               → Conv 3×3 → r,   x̂ = clip(y + tanh(r), 0, 1)

L = ½ · MSE(decode(z_q), x) + ½ · MSE(decode(μ_p), x) + β · KL(q ‖ p)
```

The idea comes from the Probabilistic U-Net. The posterior, which sees the clean page, encodes what the degradation destroyed, and the prior learns to predict that from the degraded page alone.

In practice the posterior does carry information: decoding from it gives MSE 0.007, compared with 0.013 from the prior. At inference, though, the prior adds almost nothing beyond the branch (swap ratio 1.04, 1.11, 1.00). The model therefore fails the latent rule. It restores well, but mainly through its CNN branch.

## 6. Evaluation methods

### 6.1 Image metrics

| Metric | Definition | Better |
|---|---|---|
| **Gradient MAE** (primary) | Mean absolute difference between the horizontal and vertical pixel differences of `x̂` and `x`; sensitive to edges and strokes | lower |
| PSNR | −10 log₁₀(MSE), computed per page, then averaged | higher |
| SSIM | Structural similarity (scikit-image) | higher |
| Text F1 | Pixels below 0.5 count as text; F1 overlap with the clean page's text pixels (not an OCR score) | higher |

### 6.2 OCR metrics

Every method is read by Tesseract (English, `--psm 6`). Text is lowercased and whitespace is collapsed before scoring.

- **CER / WER:** Levenshtein edits at character or word level, summed over pages and divided by the total reference length.
- **Number accuracy:** every run of digits in the reference is a token, and the score is the share recovered exactly (as a multiset). This catches restorations that change figures, which CER can hide.

### 6.3 Latent swap test

This test asks whether the decoder actually uses `z`.

1. From the validation split, take one page per distinct clean image (6 pages) and its moderate degradation.
2. Take the 4 most text-dense patches of each page (24 patches) and encode them to `μ`.
3. Decode each patch twice: once with its own code, and once with the codes rolled by 4 positions, so it receives a code from a different page while keeping its own input `y`.
4. Swap ratio = MSE with swapped codes ÷ MSE with the correct codes. The MSE with an all-zero code and the mean KL are recorded too.

A ratio of 1.0 means the latent is ignored. **Rule: a design counts as a working VAE only if its ratio is at least 1.10 in every seed.**

### 6.4 Benchmarks

| Benchmark | Pages | Conditions | Role |
|---|---|---|---|
| Validation (Kaggle) | 24 | original, mild, moderate, severe | Checkpoint selection and model choice |
| Kaggle test | 20 | original, mild, moderate, severe | Notebook 01's benchmark; descriptive only in notebook 05, because it had already been looked at |
| OCR development pages | 30 generated report pages (768 × 1024 px, exact transcripts) | mild, moderate, severe | The same pages as notebook 01; seen during development, so not a clean test |
| **Fresh holdout** | 30 generated invoice-style pages (768 × 1024 px) | mild, moderate, severe, **stained** | The final test, used once after the winner was fixed |

**Holdout pages:**

- **Content:** each page has an invoice number, a date, and 7 sentences from a new sentence pool. Each sentence is followed by a line of codes and totals.
- **Fonts:** DejaVu Sans Mono, STIX General, STIX General Italic and DejaVu Serif Italic, at 18–25 pt.
- **Stained condition:** a light blur, a smooth random shading field that darkens the page by up to 50%, and noise σ 0.02. Staining never appears in training.
- **Generation key:** the pages were generated with key `holdout-all-v1`, which no earlier experiment used.

### 6.5 Confidence intervals

The intervals use a paired page bootstrap:

1. For each page, average the metric over seeds and conditions.
2. Take the difference between two methods.
3. Resample the 30 pages with replacement 5,000 times.
4. Report the 2.5th and 97.5th percentiles.

This covers page-to-page variation but not training-seed variation.

### 6.6 Classical references

- **No restoration:** the degraded input itself.
- **Unsharp masking:** PIL `UnsharpMask`, radius 2, 150%.
- **Median background removal:** keep pixels at least 0.1 darker than a 23 × 23 median-filtered background, and make every other pixel white.

## 7. Results

### 7.1 Stage 1: baseline vs residual (notebook 01, seed 42)

Kaggle test split, 20 pages × 4 conditions:

| Metric | Baseline VAE | Residual VAE |
|---|---:|---:|
| Gradient MAE ↓ | 0.05213 | **0.04724** |
| PSNR ↑ | 19.14 dB | **20.91 dB** |
| SSIM ↑ | 0.8573 | **0.8725** |
| Text F1 ↑ | 0.7407 | **0.7675** |

On the 30 OCR pages, CER fell from 6.42% to 5.92%, but WER rose from 18.86% to 19.34%. The residual VAE's advantage came mostly from the original Kaggle images; moderate and severe blur sometimes favoured the baseline. Both models erased thin strokes. Notebook 05 confirms the residual advantage in all three seeds.

### 7.2 Validation comparison and latent test (notebook 05, 3 seeds)

| Model | Grad. MAE ↓ (mean ± sd) | PSNR ↑ | SSIM ↑ | Text F1 ↑ | Swap ratio (seeds 42 / 43 / 44) | Mean KL |
|---|---:|---:|---:|---:|---|---:|
| `baseline` | 0.0584 ± 0.0003 | 18.60 | 0.844 | 0.714 | 4.69 / 4.65 / 4.69 | 1.37 |
| `residual` | 0.0522 ± 0.0014 | 20.35 | 0.862 | 0.736 | 2.99 / 2.44 / 3.44 | 0.95 |
| `cnn` | 0.0410 ± 0.0005 | 23.54 | 0.908 | 0.817 | – | – |
| `detail` | 0.0407 ± 0.0006 | 23.58 | 0.911 | 0.821 | 1.00 / 1.00 / 1.00 | 0.00 |
| `detail_small` | 0.0428 ± 0.0002 | 22.92 | 0.904 | 0.814 | 1.00 / 1.00 / 1.00 | 0.00 |
| `detail_skip` | 0.0407 ± 0.0010 | 23.70 | 0.910 | 0.820 | 1.00 / 1.00 / 1.00 | 0.00 |
| `detail_lat8` | 0.0413 ± 0.0012 | 23.45 | 0.907 | 0.815 | 1.00 / 1.00 / 1.00 | 0.00 |
| `detail_resize` | 0.0411 ± 0.0004 | 23.50 | 0.909 | 0.821 | 1.00 / 1.00 / 1.00 | 0.00 |
| `detail_gate` | 0.0410 ± 0.0004 | 23.53 | 0.909 | 0.817 | 1.00 / 1.00 / 1.00 | 0.00 |
| `detail_fb` | 0.0424 ± 0.0001 | 22.89 | 0.903 | 0.811 | 1.23 / 1.20 / 1.18 | 0.48 |
| `hires_lat4` | 0.0414 ± 0.0001 | 23.11 | 0.908 | 0.818 | 5.44 / 5.38 / 5.33 | 0.67 |
| **`hires_lat8`** | **0.0408 ± 0.0007** | 23.34 | **0.911** | **0.824** | **5.40 / 5.25 / 5.44** | 0.54 |
| `hires_het` | 0.0542 ± 0.0031 | 19.72 | 0.828 | 0.582 | 1.82 / 1.74 / 2.34 | 4.92 |
| `cvae` | 0.0409 ± 0.0005 | 23.77 | 0.906 | 0.810 | 1.04 / 1.11 / 1.00 | 0.71 |

Observations:

- **Residual beats baseline** in every seed.
- **Every bypass design collapses:** its swap ratio is exactly 1.00, its KL is 0, and decoding from a zero code gives the same error as decoding from the correct code (0.0126 vs 0.0126 for `detail`).
- **`hires_lat8` uses its latent heavily.** Decoding from a zero code raises the patch MSE from 0.0123 to 0.0694, and swapping codes raises the error more than fivefold.
- **`hires_lat8` matches the CNN and the collapsed detail VAEs** on validation gradient MAE. It also has the best SSIM and text F1.

### 7.3 Winner selection

Six VAEs pass the latent rule: `hires_lat8`, `hires_lat4`, `detail_fb`, `residual`, `hires_het` and `baseline`. Seven fail: every `detail` variant and `cvae`.

Among those that pass, `hires_lat8` has the lowest validation gradient MAE: 0.0408, compared with 0.0414 for `hires_lat4` and 0.0522 for the residual VAE. That makes it the **winner**. Its best seed (42, validation gradient MAE 0.0399, best epoch 40) is exported.

### 7.4 Kaggle test split (descriptive)

20 pages × 4 conditions, mean of 3 seeds:

| Model | Grad. MAE ↓ | PSNR ↑ | SSIM ↑ | Text F1 ↑ |
|---|---:|---:|---:|---:|
| No restoration | 0.0688 | 16.60 | 0.677 | 0.556 |
| Median background | 0.0584 | 19.08 | 0.804 | 0.560 |
| Baseline VAE | 0.0520 | 19.17 | 0.857 | 0.746 |
| `hires_het` | 0.0502 | 19.98 | 0.834 | 0.599 |
| Residual VAE | 0.0470 | 20.89 | 0.873 | 0.765 |
| `detail_small` | 0.0396 | 23.31 | 0.909 | 0.827 |
| `cvae` | 0.0382 | 24.12 | 0.911 | 0.824 |
| Plain CNN | 0.0378 | 23.90 | 0.914 | 0.832 |
| **`hires_lat8`** | **0.0375** | 23.83 | **0.917** | **0.841** |

### 7.5 OCR on the development pages

30 pages × 3 levels, mean of 3 seeds. These pages were already used during development, so this table only shows the earlier pattern.

| Method | CER ↓ | WER ↓ | Number accuracy ↑ |
|---|---:|---:|---:|
| No restoration | 7.67% | 17.23% | 87.8% |
| Median background | 9.66% | 22.12% | 83.1% |
| Unsharp masking | 24.19% | 27.30% | 76.2% |
| Baseline VAE | 6.72% | 20.61% | 86.6% |
| Residual VAE | 6.18% | 19.53% | 85.9% |
| Plain CNN | 4.02% | 13.77% | 90.5% |
| `detail` | 3.58% | 12.20% | 90.6% |
| `detail_resize` | 3.70% | 12.39% | 91.5% |
| `cvae` | 3.67% | 11.71% | 91.1% |
| `hires_lat4` | 4.11% | 14.20% | 90.7% |
| `hires_lat8` | 4.27% | 15.10% | 91.3% |
| `detail_fb` | 4.66% | 14.71% | 88.7% |
| `hires_het` | 5.87% | 16.11% | 87.4% |

On these pages the collapsed detail VAEs read slightly better than `hires_lat8`. On the fresh holdout, where most of the stroke damage comes from heavy blur and stains, `hires_lat8` and the CNN are level (section 7.6).

### 7.6 Fresh holdout: the final test

30 pages × 4 conditions; model rows are means over 3 seeds.

| Method | PSNR ↑ | SSIM ↑ | Grad. MAE ↓ | CER ↓ | WER ↓ | Number accuracy ↑ |
|---|---:|---:|---:|---:|---:|---:|
| No restoration | 19.59 | 0.714 | 0.0330 | 14.73% | 24.73% | 75.2% |
| Unsharp masking | 20.02 | 0.491 | 0.0475 | 18.35% | 22.00% | 77.2% |
| Median background | 23.82 | 0.923 | 0.0170 | 8.63% | 19.15% | 80.0% |
| Baseline VAE | 24.62 | 0.943 | 0.0148 | 6.97% | 17.93% | 81.5% |
| Residual VAE | 25.82 | 0.963 | 0.0131 | 6.39% | 16.81% | 81.8% |
| `hires_het` | 24.16 | 0.936 | 0.0152 | 7.92% | 17.93% | 80.8% |
| `detail_small` | 28.46 | 0.975 | 0.0104 | 4.72% | 12.77% | 86.4% |
| Plain CNN | 28.84 | 0.974 | 0.0099 | 4.65% | 12.93% | 86.8% |
| `cvae` | **29.22** | 0.975 | 0.0100 | **4.38%** | **11.93%** | **87.2%** |
| **`hires_lat8`** | 28.97 | **0.979** | **0.0098** | 4.52% | 12.70% | 86.7% |

By condition:

| PSNR (dB) | Mild | Moderate | Severe | Stained |
|---|---:|---:|---:|---:|
| No restoration | 26.34 | 21.11 | 19.00 | 11.90 |
| Median background | 26.97 | 21.55 | 19.20 | 27.55 |
| Residual VAE | 29.43 | 24.28 | 20.68 | 28.90 |
| Plain CNN | 33.97 | 27.06 | 21.65 | 32.67 |
| `cvae` | 34.45 | 27.05 | 21.43 | 33.95 |
| `hires_lat8` | 33.19 | 27.26 | 21.81 | 33.60 |

| CER | Mild | Moderate | Severe | Stained |
|---|---:|---:|---:|---:|
| No restoration | 0.01% | 2.58% | 33.68% | 22.67% |
| Median background | 0.01% | 1.69% | 32.76% | 0.04% |
| Residual VAE | 0.08% | 1.48% | 23.87% | 0.12% |
| Plain CNN | 0.04% | 0.51% | 16.83% | 1.22% |
| `cvae` | 0.04% | 0.44% | 16.96% | 0.08% |
| `hires_lat8` | 0.04% | 0.56% | 17.43% | 0.05% |

Paired page-bootstrap 95% intervals for `hires_lat8` minus each comparison:

| Comparison | PSNR (dB) | Gradient MAE | CER (points) | Number accuracy (points) |
|---|---|---|---|---|
| − no restoration | +9.38 [9.19, 9.56] | −0.0232 [−0.0238, −0.0225] | −10.2 [−13.3, −7.2] | +11.5 [7.8, 15.3] |
| − baseline VAE | +4.35 [4.12, 4.57] | −0.0049 [−0.0052, −0.0047] | −2.5 [−3.0, −1.9] | +5.3 [3.9, 6.7] |
| − residual VAE | **+3.14 [2.97, 3.32]** | −0.0032 [−0.0035, −0.0029] | **−1.9 [−2.3, −1.4]** | **+4.9 [3.7, 6.2]** |
| − plain CNN | +0.13 [0.07, 0.19] | −0.0001 [−0.0001, −0.0000] | −0.13 [−0.26, 0.00] | −0.08 [−0.61, +0.44] |

These differences are page means, so the CER differences are not identical to the pooled CERs in the table above.

How to read the holdout:

- **Against the original VAEs,** `hires_lat8` is better on every measure, with intervals far from zero.
- **Against the plain CNN,** it is marginally better on image metrics and tied on OCR. A working VAE costs nothing in quality.
- **`cvae` scores slightly higher on PSNR and OCR,** but its latent is unused. It is effectively a CNN with a decorative latent, so it cannot be reported as a working VAE.
- **Severe blur is the main open problem:** about 17% CER for every strong model.
- **On mild pages,** OCR on the unrestored input is already nearly perfect (0.01%), and restoration adds a few errors (0.04%).
- **Stains are removed almost completely** (22.7% → 0.05% CER). The classical median-background method also handles stains, but it fails on blur.
- **`hires_het` is worse than `hires_lat8` everywhere.** As explained in 5.6, predicting variance lets it avoid fixing hard pixels.

## 8. Uncertainty

A VAE can produce several restorations by sampling `z`, and their spread could signal where the output is unreliable. Notebook 05 tests this on the holdout pages (first seed, 8 samples per page). For `hires_het`, the predicted pixel variance is added to the sample variance. `detail_small`, whose latent is dead, is a **negative control**: anything it passes is not evidence.

**Definitions:**

- **Wrong pixel:** |x̂ − x| > 0.25.
- **Ranking:** the AUROC of σ for finding wrong pixels, measured within the 10% of pixels with the strongest edges and compared with edge strength (Sobel magnitude) alone. Ties are broken randomly.
- **Calibration:**
  - the share of all pixels with |x̂ − x| ≤ kσ, for k = 1, 2, 3 (a calibrated Gaussian gives 68%, 95% and 99.7%)
  - the share of wrong pixels inside ±2σ

**Verdict rule:** the uncertainty is useful only if all four conditions hold:

1. The AUROC within edges is at least 0.60.
2. It beats edge strength, with a bootstrap interval above zero.
3. At least 50% of wrong pixels fall inside ±2σ.
4. The ±2σ coverage of all pixels is between 90% and 99%.

| Model | Mean σ | AUROC in edges (σ) | AUROC in edges (edge strength) | Wrong pixels inside ±2σ | All pixels inside ±2σ | Useful? |
|---|---:|---:|---:|---:|---:|:---:|
| Baseline VAE | 0.0046 | 0.78 | 0.67 | 0.1% | 79.8% | no |
| Residual VAE | 0.0029 | 0.70 | 0.62 | 0.0% | 94.9% | no |
| `detail_small` (control) | 0.0000 | 0.77 | 0.62 | 0.0% | 94.1% | no |
| `cvae` | 0.0067 | 0.81 | 0.62 | 16.7% | 97.2% | no |
| `hires_lat8` | 0.0016 | 0.78 | 0.64 | 0.0% | 96.1% | no |
| `hires_het` | 0.0257 | **0.85** | 0.58 | **75.9%** | 99.5% | no (bands too wide) |

**No model passes.** Sample spread *ranks* risky pixels well, but so does the dead-latent control with a spread of essentially zero. Ranking alone therefore proves nothing. For `hires_lat8`, the mean spread is 0.0016, more than a hundred times smaller than the errors on wrong pixels (which exceed 0.25 by definition), so ±2σ contains none of them.

`hires_het` comes closest: its predicted variance covers 76% of wrong pixels and ranks them best. However, its bands cover 99.5% of all pixels, above the 99% bound, so it is over-cautious, and its restorations are worse.

**Abstention.** In this test, the model flags its most uncertain pixels and the remaining error rate is measured; flagging the strongest edges is the comparison. Flagging the 10% most uncertain pixels of `hires_het` leaves 0.015% wrong pixels, against 0.188% when flagging the strongest edges. For `hires_lat8`, flagging edges works slightly better than flagging by spread (0.040% vs 0.050%).

**Conclusion:** the winner's sampled spread must not be presented as a reliability measure. Calibrated per-pixel uncertainty is the clearest direction for future work, but it needs a loss that does not trade away restoration quality.

## 9. Export, app and deployment

### 9.1 Export

Notebook 05 writes the winner to `results/final_v1/export_winner/`:

- **`winner_vae.pt`:** format version 2, containing:
  - `builder`: the model name, `hires_lat8`
  - `state`: the weights
  - `config`: patch 128, stride 96, pixel range [0, 1], 1 channel
  - seed, best epoch, validation score, parameter count
  - `smoke_only = False`
- **`docrestore_winner.py`:** the exact model code from the notebook (all 14 models, `BUILDERS` and `restore_document`).
- **`README.txt`:** loading instructions.
- **`example.png` and `example_expected.npy`** (local only, see 9.3): a validation page and the notebook's restoration of it.

The notebook then reloads the export in a **fresh Python process** and checks that it reproduces the notebook's output. The maximum difference was about 1e-7.

The original baseline and residual VAEs are exported by notebook 01 to `results/phase3_20261126_184358_503503/export/` (format version 1).

### 9.2 App

[`app.py`](../app.py), using [`docrestore_runtime.py`](../docrestore_runtime.py), finds the newest complete exports and loads all three models on CPU:

1. **Model checks:** each checkpoint is checked for format, smoke-run flag, patch configuration and pixel format. Model code is imported only from a file inside the export folder.
2. **Input:** the user uploads a PNG, JPEG, TIFF or BMP up to 12 megapixels. EXIF orientation is respected, transparency is composited onto white, and only the first page of a multipage TIFF is used.
3. **Restoration:** the page is restored by the Best VAE, the Baseline VAE and the Residual VAE using the exported tiled inference. Results are shown side by side with the original, together with per-model timings and PNG downloads.
4. **Inspection:** a full-page viewer (fit, 100% or 200%) opens on the Best VAE by default, and a synchronised crop zooms into the same region in all four images.
5. **OCR:** Tesseract reads all four versions with a selectable page layout (single block, automatic or sparse), and the text can be downloaded.
6. **Background:** the About section explains how the winner was chosen and shows the auto-generated run summary (`results/final_v1/summary.txt`).

If the winner export is missing, the app warns and runs with the two original models.

On CPU, the winner takes about 0.12 s for a 540 × 258 Kaggle page, compared with about 0.02 s for each original VAE.

### 9.3 Deployment

The repository is set up for Streamlit Community Cloud:

- **`requirements.txt`:** only the app's dependencies (Streamlit, NumPy, Pillow, pytesseract, PyTorch 2.15.0). PyTorch is the CPU-only build, from the PyTorch CPU index, which keeps the install small. The full development environment is in `requirements-dev.txt`.
- **`packages.txt`:** installs `tesseract-ocr` and `tesseract-ocr-eng` on the server.
- **`.gitignore`:** keeps `results/` local except the two export folders and the run summary. The sample pages derived from the Kaggle dataset (`example.png`, `reload_example.png`, `example_expected.npy`) are excluded. In the hosted app, the "use the example" option is hidden and visitors upload their own page.

The deployment was verified in a clean environment containing only the committed files and `requirements.txt`. All three models load, and restoration and OCR run without errors. The app is deployed from share.streamlit.io: repository branch `main`, main file `app.py`, Python 3.11.

## 10. Testing

`tests/` contains 35 unit tests, all passing.

- **`test_runtime.py` (18 tests):**
  - the exports load the exact trained weights
  - restoration on the validation example, all 72 Kaggle competition pages, a held-out clean and a blurred page, tiny and odd-sized images
  - tiling and stitching identity
  - image decoding (formats, transparency, EXIF rotation, multipage TIFF, 12 MP limit)
  - OCR in all layouts
  - rejection of invalid, smoke-run and inconsistent exports
  - CPU/MPS agreement
  - the winner reproducing the notebook's saved output (difference below 1e-4)
- **`test_app.py` (17 tests):** the full Streamlit flow through Streamlit's `AppTest`:
  - startup, restoration of all four versions and PNG downloads
  - the full-page viewer at every size, and the synchronised zoom
  - OCR tabs and text downloads, and layout changes
  - state resets on new uploads, removed uploads, invalid images and export changes
  - error handling for restoration and OCR
  - CPU-only inference
  - the fallback when the winner export is missing

The tests need local files that are not in Git (the Kaggle data, the generated OCR pages, the sample pages and Tesseract):

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## 11. Reproducibility

- **Seeds:** all randomness (split, crops, degradations, holdout pages, bootstrap) comes from generators seeded by fixed keys, so reruns produce the same data.
- **Training seeds:** 42, 43 and 44. Accelerator (MPS) training may not be bitwise deterministic.
- **Notebook 05 configuration** (`results/final_v1/config.json`):
  - 40 epochs, patch 128, stride 96, batch 32, 24 patches per page
  - learning rate 0.002, β 0.001
  - latent rule 1.10, holdout key `holdout-all-v1`
  - PyTorch 2.15.0 on MPS
- **Checkpoint reuse:** with `REUSE_CHECKPOINTS = True`, notebook 05 reuses a trained checkpoint from local cache folders (`results/ablation_v1`, `results/hybrid_v1`, `results/hybrid_pilot`) only if it was trained for the same number of epochs. Otherwise it trains the model. In the saved run, 35 of the 42 model × seed combinations were reused and 7 were trained.
- **Running everything from scratch:** about 3 hours on an Apple-silicon laptop. Most of the evaluation time goes to OCR.
- **Smoke runs:** `SMOKE_ONLY = True` runs a one-epoch, one-seed, four-page check into a separate folder with separate holdout keys, so smoke runs never touch the real holdout.

## 12. Limitations

- **Generated test pages.** The holdout pages are synthetic renderings with synthetic degradations, not real scans. Their font families overlap with the development pages.
- **Small, repetitive training data.** There are 36 distinct clean pages and two text passages. The split prevents duplicates from crossing partitions, but not similar layouts.
- **Validation reuse.** The validation split was used to design and choose models over several stages, so validation scores are optimistic. The fresh holdout exists for this reason.
- **Seed variance is not in the intervals.** The bootstrap resamples pages after averaging over seeds.
- **Uncertainty is not usable yet** (section 8).
- **Scope.** Grayscale printed text only: no handwriting, photographs, colour or PDFs. Severe blur and missing strokes may not be recoverable.
- **OCR is one engine with one setting** (Tesseract, `--psm 6`). Other engines may respond differently to restoration.

## 13. Conclusions

1. **Predict the correction, not the page.** At equal size, the residual VAE beats the baseline in every seed and on every benchmark.
2. **The 4× bottleneck causes the stroke loss.** Keeping a full-resolution path removes it: validation gradient MAE drops from 0.052 to about 0.041.
3. **A bypass around the latent kills the VAE.** All six detail variants, and in practice the conditional VAE, ignore their latent. Restoration quality alone can hide this, so the latent swap test is necessary.
4. **A high-resolution latent fixes both problems.** `hires_lat8` keeps its latent heavily in use (swap ratio above 5), restores as well as a plain CNN, and beats the original residual VAE on fresh pages:
   - PSNR: +3.1 dB
   - CER: −1.9 points
   - Number accuracy: +4.9 points
5. **Sampled spread is not uncertainty.** None of the models gives calibrated uncertainty; a heteroscedastic loss helps calibration but hurts restoration.

The winning VAE is exported and runs in the Streamlit app alongside the two original models, ready for Streamlit Community Cloud.

## 14. Related work and references

DocRestore combines established techniques. Numbers in square brackets refer to the reference list below.

- **Residual learning for denoising:** DnCNN [1]; ResNet [2].
- **VAEs:** the original variational autoencoder [3].
- **Posterior collapse with powerful decoders:** [4], [5].
- **Free bits:** [6].
- **Conditional VAEs:** [7].
- **The Probabilistic U-Net:** [8].
- **High-resolution hierarchical VAEs:** NVAE [9]; VDVAE [10].
- **Heteroscedastic regression:** [11].

The project's contribution is the controlled comparison under one protocol, the explicit check that the VAE's latent is used, and OCR-level evaluation (including number accuracy) on a fresh holdout.

### References

1. K. Zhang, W. Zuo, Y. Chen, D. Meng and L. Zhang, "Beyond a Gaussian denoiser: residual learning of deep CNN for image denoising," *IEEE Transactions on Image Processing*, vol. 26, no. 7, 2017.
2. K. He, X. Zhang, S. Ren and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2016.
3. D. P. Kingma and M. Welling, "Auto-encoding variational Bayes," in *Proc. International Conference on Learning Representations (ICLR)*, 2014.
4. S. R. Bowman, L. Vilnis, O. Vinyals, A. Dai, R. Jozefowicz and S. Bengio, "Generating sentences from a continuous space," in *Proc. SIGNLL Conference on Computational Natural Language Learning (CoNLL)*, 2016.
5. X. Chen, D. P. Kingma, T. Salimans, Y. Duan, P. Dhariwal, J. Schulman, I. Sutskever and P. Abbeel, "Variational lossy autoencoder," in *Proc. ICLR*, 2017.
6. D. P. Kingma, T. Salimans, R. Jozefowicz, X. Chen, I. Sutskever and M. Welling, "Improved variational inference with inverse autoregressive flow," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2016.
7. K. Sohn, H. Lee and X. Yan, "Learning structured output representation using deep conditional generative models," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2015.
8. S. A. A. Kohl, B. Romera-Paredes, C. Meyer, J. De Fauw, J. R. Ledsam, K. H. Maier-Hein, S. M. A. Eslami, D. J. Rezende and O. Ronneberger, "A probabilistic U-Net for segmentation of ambiguous images," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2018.
9. A. Vahdat and J. Kautz, "NVAE: a deep hierarchical variational autoencoder," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2020.
10. R. Child, "Very deep VAEs generalize autoregressive models and can outperform them on images," in *Proc. ICLR*, 2021.
11. A. Kendall and Y. Gal, "What uncertainties do we need in Bayesian deep learning for computer vision?" in *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.
12. Kaggle, "Denoising Dirty Documents" (competition dataset), https://www.kaggle.com/c/denoising-dirty-documents.
13. R. Smith, "An overview of the Tesseract OCR engine," in *Proc. International Conference on Document Analysis and Recognition (ICDAR)*, 2007.

The reference details were written from memory of the original publications. Check titles, authors, venues and years against the sources before submitting this report.
