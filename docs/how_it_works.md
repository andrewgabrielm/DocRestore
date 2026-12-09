# How DocRestore works

This document explains every model and evaluation procedure in DocRestore, from the original two VAEs (notebook 01) to the architecture ablation (notebook 02) and the VAE hybrids (notebook 03). Numbers quoted here come from the saved executions of those notebooks.

| Notebook | Code | Purpose |
|---|---|---|
| `notebooks/01_docrestore_final.ipynb` | inside the notebook | Original baseline and residual VAEs |
| `notebooks/02_architecture_ablation.ipynb` | `docrestore_ablation.py` | Which architectural change fixes stroke loss |
| `notebooks/03_vae_hybrids.ipynb` | `docrestore_hybrids.py` | VAE designs whose latent stays in use |

Notation: `y` is the degraded image, `x` the clean target, `x̂` the restoration. Pixels are grayscale in `[0, 1]`. Shapes are written channels × height × width for one 128 × 128 patch.

---

## 1. Shared pipeline

### 1.1 Data and split

The Kaggle *Denoising Dirty Documents* data has 144 dirty/clean pairs (540 px wide, 258 or 420 px tall) and 72 unpaired competition images. The clean targets contain only 36 distinct images, each repeated four times, and reuse two text passages.

Before splitting, notebook 01 groups pages that are identical or near-identical (thumbnail mean absolute difference below 0.025) with union-find, then assigns whole groups to partitions: 100 train, 24 validation and 20 test pages, saved in `data/splits.json`. Notebooks 02 and 03 never load the test pages.

### 1.2 Degradations

Synthetic degradation applies Gaussian blur and then Gaussian noise to a clean page:

| Severity | Blur σ | Noise σ |
|---|---|---|
| Mild | 0.5–1.0 | 0.010–0.020 |
| Moderate | 1.0–1.75 | 0.020–0.035 |
| Severe | 1.75–2.5 | 0.035–0.050 |

Validation and test pages are evaluated under four fixed conditions: the original Kaggle dirty image plus one mild, moderate and severe version. Each fixed version uses a random generator seeded from the page id and severity, so every method sees exactly the same input.

### 1.3 Training crops

Each epoch builds a fresh set of 128 × 128 crops, deterministically from `(seed, epoch, page)`:

1. For each training page, draw one synthetic recipe: a severity, then blur + noise (60%), blur only (20%) or noise only (20%).
2. Draw 24 crop positions per page. With 80% probability the crop is taken from a position containing text (more than 1% dark pixels); otherwise from anywhere.
3. For each crop, the input is the Kaggle dirty image (50%), the synthetic version (45%) or the clean page itself (5%). The clean case teaches the model to leave clean content alone.

All models with the same seed see identical crops in identical order, so differences come from the architecture.

### 1.4 Optimisation

| Setting | Value |
|---|---|
| Optimiser | Adam, learning rate 0.002 |
| Batch | 32 crops |
| Epochs | 40 |
| Seeds | 42 (notebook 01); 42, 43, 44 (notebooks 02, 03) |
| Checkpoint | Lowest full-page validation gradient MAE, checked at epoch 1 and every 5 epochs |

### 1.5 Loss

Every VAE minimises

```
L = MSE(x̂, x) + β · KL,     β = 0.001
KL = mean over latent elements of  -½ (1 + log σ² − μ² − σ²)
```

Both terms are means, not sums, so β = 0.001 is small relative to typical MSE values around 0.01. The plain CNN control uses MSE only. The conditional VAE uses a different KL (section 5.3).

### 1.6 Full-page inference

Models work on 128 × 128 patches, but pages are larger:

1. Pad the page on the bottom and right with white (255) so a sliding grid fits exactly.
2. Cut overlapping patches with stride 96 (32 px overlap).
3. Run each batch of 32 patches through the model. VAEs use the latent mean `μ`, not a sample, so output is deterministic.
4. Add each patch output into a running sum and coverage count, then divide (overlaps are averaged).
5. Crop away the padding to recover the original size.

A unit test in notebook 01 confirms that tiling then stitching the unmodified input returns it exactly.

---

## 2. Original models (notebook 01)

![Baseline VAE versus residual VAE](../architecture_vae_vs_residual_vae.png)

### 2.1 Shared layers

```
y: 1×128×128
 │ Conv 3×3, stride 2, 1→16, ReLU          16×64×64
 │ Conv 3×3, stride 2, 16→32, ReLU         32×32×32
 ├─ Conv 1×1, 32→4  →  μ                    4×32×32
 └─ Conv 1×1, 32→4  →  log σ² (clamped to [−10, 10])
z = μ + σ ⊙ ε,  ε ~ N(0, I)    (training)
z = μ                          (inference)
 │ ConvTranspose 4×4, stride 2, 4→16, ReLU 16×64×64
 │ ConvTranspose 4×4, stride 2, 16→1       r: 1×128×128
```

Parameters: 160 + 4,640 + 132 + 132 + 1,040 + 257 = **6,361**.

The latent holds 4 × 32 × 32 = 4,096 values for 16,384 pixels: a 4× bottleneck.

### 2.2 The only difference: the output rule

| Model | Output |
|---|---|
| Baseline | `x̂ = sigmoid(r)`: the decoder draws the whole page |
| Residual | `x̂ = clip(y + tanh(r), 0, 1)`: the decoder draws a correction |

The residual rule adds no parameters. The degraded input reaches the output directly, so the decoder only has to say what to change.

### 2.3 What notebook 01 found

The residual VAE beat the baseline on average (test gradient MAE 0.0472 vs 0.0521, PSNR 20.91 vs 19.14 dB). Most of the gain was on the original Kaggle images; moderate and severe blur often favoured the baseline, and OCR on moderate pages got worse after restoration. Both models erased thin strokes, for example turning `e` into `c`, which points to the 4× bottleneck.

---

## 3. Architecture ablation (notebook 02)

Question: does a path that stays at full resolution stop the stroke loss, and which change matters?

### 3.1 Plain CNN control (`cnn`, 4,945 parameters)

```
y → Conv 3×3 1→16, ReLU
  → Conv 3×3 16→16, dilation 2, ReLU
  → Conv 3×3 16→16, dilation 4, ReLU
  → Conv 3×3 16→1 → r
x̂ = clip(y + tanh(r), 0, 1)
```

There is no latent and no downsampling. Dilation widens each layer's view (receptive field 15 × 15 pixels) without losing resolution. This control answers whether the VAE is needed at all.

### 3.2 Detail VAE (`detail`, 13,177 parameters)

The original residual VAE plus a full-resolution branch:

```
         y: 1×128×128
   ┌─────┴──────────────────────────────┐
 encoder (as §2.1)                  branch: three 3×3 convs,
   μ, log σ²: 4×32×32               dilation 1, 2, 4, 16 channels
   z                                     16×128×128
 ConvT 4→16, ReLU   16×64×64               │
 ConvT 16→8, ReLU    8×128×128             │
   └──────────── concatenate ──────────────┘
              24×128×128
        Conv 3×3, 24→1 → r
        x̂ = clip(y + tanh(r), 0, 1)
```

### 3.3 One change at a time

| Variant | Change relative to `detail` | Parameters |
|---|---|---:|
| `detail_small` | Narrower layers, matched to the original 6,361 budget | 6,324 |
| `detail_skip` | The 16×64×64 first encoder feature is concatenated into the second decoder layer (U-Net-style skip) | 15,225 |
| `detail_lat8` | 8 latent channels instead of 4 | 14,465 |
| `detail_resize` | Nearest-neighbour upsampling + 3×3 conv instead of transposed convolution (avoids checkerboard artefacts) | 11,833 |
| `detail_gate` | The output layer produces two maps; `x̂ = y + tanh(r) · sigmoid(g)`, so the model can learn to leave regions untouched | 13,394 |

### 3.4 Result: better restoration, dead latent

| Validation, mean of 3 seeds | Gradient MAE ↓ | PSNR ↑ |
|---|---:|---:|
| Residual VAE | 0.0522 | 20.35 |
| Plain CNN | 0.0410 | 23.54 |
| `detail` | 0.0407 | 23.58 |
| `detail_small` | 0.0428 | 22.92 |

Every `detail` variant beat the residual VAE in every seed, including the size-matched one. The skip, gate, resize and 8-channel changes were within seed noise of each other.

But in all 18 `detail` runs the latent was ignored: swapping latent codes between pages changed the error by 0% and the KL fell to about 0 (section 6.1).

**Why it collapses.** The branch receives the full degraded image at full resolution and can produce the whole correction by itself. Encoding anything in `z` costs KL and buys nothing the branch does not already know, because `z` is computed from the same `y`. The optimiser therefore sets the posterior equal to the prior. This is the standard posterior-collapse effect seen when a VAE decoder can bypass the latent.

---

## 4. Why notebook 03 was needed

The project must remain a VAE, so the latent has to do real work. Two ways to achieve that:

1. **Remove the bypass**, so corrections can only travel through `z`, but make `z` high-resolution enough not to destroy strokes (`hires_lat8`).
2. **Give `z` information the input lacks**: during training, let the encoder see the clean target (`cvae`).

A third attempt, `detail_fb` (free bits, KL warm-up and randomly dropping the branch), was tried in the pilot and kept the latent only weakly active (swap ratio 1.23) with worse OCR, so it was not pursued.

---

## 5. VAE hybrids (notebook 03)

### 5.1 High-resolution-latent VAE (`hires_lat8`, 9,601 parameters): recommended

```
y: 1×128×128
 │ Conv 3×3, 1→16, ReLU                       16×128×128
 │ Conv 3×3, 16→16, dilation 2, ReLU          16×128×128
 │ Conv 3×3, 16→16, stride 2, ReLU            16×64×64
 ├─ Conv 1×1, 16→8 → μ                         8×64×64
 └─ Conv 1×1, 16→8 → log σ² (clamped)
z = μ + σ ⊙ ε  (training),  z = μ  (inference)
 │ ConvTranspose 4×4, stride 2, 8→16, ReLU    16×128×128
 │ Conv 3×3, 16→16, dilation 2, ReLU          16×128×128
 │ Conv 3×3, 16→1                              r: 1×128×128
x̂ = clip(y + tanh(r), 0, 1)
```

How it differs from the original residual VAE:

| | Residual VAE | `hires_lat8` |
|---|---|---|
| Downsampling steps | 2 (128 → 32) | 1 (128 → 64) |
| Latent | 4×32×32 = 4,096 values | 8×64×64 = 32,768 values |
| Layers at full resolution | none | 2 in encoder, 2 in decoder, with dilation |
| Path from input to output | residual only | residual only |

Because there is no branch, every correction must be decoded from `z`, so the latent cannot collapse. Because `z` is 64 × 64, a single downsampling step loses far less stroke detail than two. The dilated layers give the encoder and decoder context around each pixel without further downsampling.

The latent has more values than the patch has pixels, so it is not a compressive bottleneck. Describe it as a high-resolution-latent VAE. With 4 channels (`hires_lat4`, exactly as many values as pixels) it was slightly worse in the pilot.

Loss: the standard MSE + 0.001 · KL of section 1.5.

### 5.2 Conditional VAE (`cvae`, 10,953 parameters)

The conditional VAE learns a distribution over restorations given the degraded page. Training and inference use different encoders:

```
Training                                   Inference
posterior net q(z | y, x):                 prior net p(z | y):
  input cat(y, x): 2×128×128                 input y: 1×128×128
  Conv s2 2→8, ReLU; Conv s2 8→16, ReLU      same layers, 1→8→16
  Conv 1×1 16→8 → μ_q, log σ²_q: 4×32×32     → μ_p, log σ²_p: 4×32×32
  z = μ_q + σ_q ⊙ ε                          z = μ_p

Decoder (shared):
  z → ConvT 4→16, ReLU → ConvT 16→8, ReLU         8×128×128
  y → branch: 3×3 convs, dilation 1, 2, 4         16×128×128
  concatenate → Conv 3×3, 24→1 → r
  x̂ = clip(y + tanh(r), 0, 1)
```

Loss:

```
L = ½ · MSE(decode(z_q), x)          z_q sampled from the posterior
  + ½ · MSE(decode(μ_p), x)          keeps inference accurate
  + β · KL(q ‖ p)
KL(q ‖ p) = mean of ½ [ log σ²_p − log σ²_q + (σ²_q + (μ_q − μ_p)²) / σ²_p − 1 ]
```

The idea is that the posterior, which sees the clean page, encodes what blur destroyed, and the prior learns to predict that from the degraded page alone. This design is closely related to the Probabilistic U-Net (Kohl et al., 2018).

In practice the posterior does carry information (decoding from the posterior gives MSE 0.007, against 0.013 from the prior mean), but at inference the prior mean adds little beyond the branch: swap ratio 1.04, 1.11 and 1.00 across seeds. It fails the latent rule in two of three seeds, so it should not be reported as a working VAE.

### 5.3 Results (30-page holdout, 3 seeds)

| Model | Parameters | PSNR ↑ | CER ↓ | Number accuracy ↑ | Latent swap ratio |
|---|---:|---:|---:|---:|---|
| No restoration | – | 19.28 | 13.4% | 78.0% | – |
| Baseline VAE | 6,361 | 24.46 | 6.8% | 81.3% | 4.65–4.69 |
| Residual VAE | 6,361 | 25.57 | 6.3% | 81.5% | 2.44–3.44 |
| Plain CNN | 4,945 | 28.54 | 4.7% | 87.1% | – |
| **`hires_lat8`** | 9,601 | 28.71 | 4.5% | 87.1% | **5.25–5.44** |
| `cvae` | 10,953 | 28.95 | 4.4% | 87.3% | 1.00–1.11 |

Compared with the residual VAE, `hires_lat8` gains 3.15 dB PSNR (95% interval 2.97 to 3.31), lowers CER by 1.8 points and raises number accuracy by 5.6 points. It is level with the plain CNN while remaining a verified VAE. Severe blur remains hard (about 17% CER for all strong models), and on mild pages the unrestored input reads slightly better than any model.

---

## 6. Evaluation methods

### 6.1 Latent swap test

Purpose: check that the decoder actually uses `z`.

1. From the validation split, take one page per distinct clean image (6 pages) and its moderate degradation.
2. Take the 4 most text-dense patches of each page (24 patches).
3. Encode them to `μ`. Decode with the correct codes and with codes rolled by 4 positions, so each patch receives a code from a different page while keeping its own input `y`.
4. Swap ratio = MSE with swapped codes ÷ MSE with correct codes. MSE with all-zero codes is also recorded.

A ratio of 1.0 means the latent is ignored. **Rule: a design counts as a working VAE only if the ratio is at least 1.10 in every seed.** Per-channel KL is reported alongside; values near 0 also indicate an unused latent.

### 6.2 Image metrics

| Metric | Definition | Better |
|---|---|---|
| Gradient MAE (primary) | Mean absolute difference between horizontal and vertical pixel differences of `x̂` and `x`; sensitive to edges and strokes | Lower |
| PSNR | −10 log₁₀(MSE), computed per page then averaged | Higher |
| SSIM | Structural similarity (scikit-image) | Higher |
| Text F1 | Pixels below 0.5 counted as text; F1 overlap with the clean page's text pixels. Not an OCR score | Higher |

### 6.3 OCR metrics

All methods use Tesseract (English, `--psm 6`). Text is lowercased and whitespace collapsed.

- **CER / WER:** Levenshtein edits at character / word level, summed over pages and divided by total reference length.
- **Number accuracy:** every run of digits in the reference is a token; the share recovered exactly, counted as a multiset. This catches restorations that change figures, which CER can hide.

### 6.4 Holdout pages

Generated pages with exact transcripts, never used for training or model choice:

- 30 pages of 768 × 1024 px, invoice-style: an invoice number, a date, then 7 sentences each followed by a line of codes and totals.
- Fonts: DejaVu Sans Mono, STIX General, STIX General Italic, DejaVu Serif Italic, 18–25 pt.
- Four conditions: mild, moderate and severe blur + noise, and **stained** (light blur, a smooth random shading field that darkens up to 50%, noise σ 0.02). Staining is not in the training recipes.

Notebook 02 and notebook 03 each use a different holdout (new random keys; notebook 03 also uses a new sentence pool). Each holdout was evaluated once.

### 6.5 Confidence intervals

Paired page bootstrap: for each page, average the metric over seeds and conditions, take the difference between two methods, resample the 30 pages with replacement 5,000 times and report the 2.5th and 97.5th percentiles. This covers page-to-page variation but not training-seed variation.

### 6.6 Uncertainty test

A VAE can produce several restorations by sampling `z`. The test asks whether their spread warns of errors.

1. Restore each holdout page with `z = μ` and with 8 samples `z = μ + σ ⊙ ε`; spread = per-pixel standard deviation of the samples.
2. A pixel is **wrong** if |x̂ − x| > 0.25.
3. **Ranking:** AUROC of spread for finding wrong pixels, overall and within the 10% of pixels with the strongest edges (Sobel magnitude of x̂), compared with the AUROC of edge strength itself.
4. **Magnitude:** coverage = share of wrong pixels whose clean value lies within x̂ ± 2 × spread.

**Rule:** spread is useful only if the within-edge AUROC is at least 0.60, beats edge strength with a bootstrap interval above zero, and coverage of wrong pixels is at least 50%.

The coverage condition was added after a smoke test showed that `detail_small`, whose latent is dead, passed the ranking condition alone. AUROC ignores magnitude, so even a spread of 0.0002 can rank pixels well. The coverage condition makes a dead latent fail automatically.

Result: no model passed. Spread ranks risky pixels well (AUROC about 0.78–0.81 within edges), but the dead-latent control does almost as well, and coverage of wrong pixels is 0% for `hires_lat8` and 15.8% for `cvae`. The sampled spread is far smaller than the real error, so it should not be presented as a reliability measure.

---

## 7. Summary

1. Predicting a residual correction beats reconstructing the whole page; this held in all three seeds.
2. The original 4× bottleneck erases thin strokes.
3. A full-resolution bypass fixes restoration but makes the VAE ignore its latent.
4. A high-resolution latent with dilated full-resolution layers (`hires_lat8`) restores as well as a plain CNN while keeping the latent in use.
5. Sample spread does not yet give usable uncertainty.

### Related work

The components are established techniques: residual learning for denoising (DnCNN, Zhang et al., 2017; ResNet, He et al., 2016), posterior collapse with powerful decoders (Bowman et al., 2016; Chen et al., 2017), free bits (Kingma et al., 2016), conditional VAEs (Sohn et al., 2015), the Probabilistic U-Net (Kohl et al., 2018) and high-resolution hierarchical VAEs (NVAE, Vahdat & Kautz, 2020; VDVAE, Child, 2021). The contribution of DocRestore is the controlled comparison, the verification that the latent is used, and OCR-level evaluation. Check these citations against the original papers before relying on them.

### Limits

- Holdout pages are generated, not real scans, and share font families across notebooks 02 and 03.
- The validation split reuses text passages seen in training, and was used to choose designs.
- Bootstrap intervals do not include seed variance.
- Some seed-44 training times in notebook 02 are inflated by a paused machine; times are not comparable.
