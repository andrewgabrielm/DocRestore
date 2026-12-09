# DocRestore

**DocRestore** is a document-image restoration project that compares two small Variational Autoencoders (VAEs) for cleaning degraded images of printed documents.

The project investigates whether a residual connection can help a VAE preserve document details more effectively. The **Baseline VAE** reconstructs the complete clean image from its latent representation. The **Residual VAE** predicts a correction to the degraded input and adds that correction to the original image.

Both models use the same convolutional architecture and have **6,361 trainable parameters**. They are trained with the same data, optimizer, training schedule and loss function. This keeps the comparison focused on the effect of the residual output connection rather than a larger model or a different training setup.

The project includes a training and evaluation notebook, exported model checkpoints, and a local Streamlit application for restoration and OCR comparison.

## Contents

- [Project goal](#project-goal)
- [How the models work](#how-the-models-work)
- [Training objective](#training-objective)
- [Dataset and data preparation](#dataset-and-data-preparation)
- [Training procedure](#training-procedure)
- [Inference and image restoration](#inference-and-image-restoration)
- [Evaluation methodology](#evaluation-methodology)
- [Experimental results](#experimental-results)
- [Streamlit application](#streamlit-application)
- [Environment setup](#environment-setup)
- [Run the application](#run-the-application)
- [Reproduce the experiment](#reproduce-the-experiment)
- [Project structure](#project-structure)
- [Tests](#tests)
- [Limitations and interpretation](#limitations-and-interpretation)

## Project goal

Printed documents can become difficult to read because of blur, noise and other image degradation. This can also make downstream Optical Character Recognition (OCR) less reliable.

The goal of DocRestore is to take a degraded grayscale document image and produce a restored version that is visually closer to its clean reference. The project focuses on **printed document images**, not handwriting or general-purpose photo restoration.

The experiment compares:

1. **Baseline VAE:** learns to reconstruct the entire clean document image.
2. **Residual VAE:** learns a correction that is added to the original degraded image.

The main research question is: **Does predicting a residual correction improve document reconstruction compared with reconstructing the whole image, when the model size and training setup are held constant?**

## How the models work

### Shared VAE components

Both models use the same Variational Autoencoder structure:

1. **Input:** a degraded, single-channel grayscale document image, represented with pixel values in the range `[0, 1]`.
2. **Encoder:** convolutional layers extract image features and compress the input into a smaller representation.
3. **Latent distribution:** the encoder predicts a latent mean (`μ`) and log variance (`log σ²`). These describe a probability distribution for the compressed representation.
4. **Sampling:** during training, the model samples a latent vector using the reparameterization trick.
5. **Decoder:** convolutional layers use the sampled latent vector to produce an image or an image correction, depending on the model.

The latent sample is calculated as:

\[
 z = \mu + \sigma \odot \epsilon,
 \qquad \epsilon \sim \mathcal{N}(0, I),
 \qquad \sigma = \exp\left(\frac{1}{2}\log\sigma^2\right)
\]

The reparameterization trick makes it possible to sample a latent vector while still allowing gradients to pass through the encoder during training. The KL-divergence term in the loss encourages the learned latent distribution to remain close to a standard normal distribution.

### Baseline VAE: reconstruct the complete image

The Baseline VAE sends the degraded image through the encoder, samples a latent vector, and passes that vector through the decoder. The decoder predicts the complete reconstructed image:

\[
 \hat{y}_{\text{base}} = \operatorname{sigmoid}(D(z))
\]

Here, `D` represents the decoder. The sigmoid output constrains reconstructed pixel values to `[0, 1]`.

Because the decoder is responsible for generating the complete image, information lost during compression can be difficult to recover. Small character strokes, punctuation and sharp edges may therefore become blurred.

### Residual VAE: predict a correction

The Residual VAE uses the same encoder and latent representation. Its decoder predicts a correction instead of reconstructing the whole document. The original degraded input is carried directly to the output through a residual connection:

\[
 r = \tanh(D(z))
\]

\[
 \hat{y}_{\text{res}} = \operatorname{clip}(x + r, 0, 1)
\]

Where:

- `x` is the original degraded input image.
- `r` is the correction predicted by the decoder.
- `tanh` bounds the predicted correction.
- `clip` keeps the final pixel values within `[0, 1]`.

The direct connection allows the original image information to reach the output. The decoder can focus on predicting changes needed to improve the image rather than generating every pixel from scratch.

This residual connection adds **no trainable parameters**. The models retain the same parameter count of 6,361.

### Architecture diagram

The diagram below compares the two information flows. The upper path is the Baseline VAE; the lower path is the Residual VAE with the direct input-to-output connection.

![Baseline VAE versus Residual VAE architecture](docs/architecture_vae_vs_residual_vae.png)

### Architecture summary

| Component | Baseline VAE | Residual VAE |
|---|---|---|
| Encoder | Convolutional encoder | Same convolutional encoder |
| Latent representation | Mean, log variance and sampled latent vector | Same latent representation |
| Decoder output | Complete reconstructed image | Predicted image correction |
| Output operation | Sigmoid | Tanh correction, addition to input, then clipping |
| Trainable parameters | 6,361 | 6,361 |

## Training objective

Both models are optimized using a reconstruction term and a KL-divergence regularization term:

\[
 \mathcal{L} = \mathcal{L}_{\text{MSE}} + \beta\,\mathcal{L}_{\text{KL}},
 \qquad \beta = 0.001
\]

- **MSE reconstruction loss:** penalizes pixel-level differences between the model output and the corresponding clean target image.
- **KL-divergence loss:** regularizes the encoder's latent distribution toward a standard normal distribution.
- **β = 0.001:** controls the weight of the KL-divergence contribution.

The same loss definition and coefficient are used for both models. The experiment therefore compares the two output strategies under a matched objective.

## Dataset and data preparation

### Source dataset

The project uses the Kaggle **Denoising Dirty Documents** dataset. It contains:

- **144 paired images:** degraded document images with corresponding clean targets.
- **72 unpaired competition images:** degraded images without clean targets.

All paired source and target images decode with matching dimensions. Raw data is expected under:

- `data/raw/train/`
- `data/raw/train_cleaned/`
- `data/raw/test/`

The 72 unpaired images are used only for qualitative checks because there is no clean target against which to calculate reference-based image metrics.

### Duplicate-aware split

The paired clean targets contain 36 distinct images, each repeated four times, and reuse two text passages. To reduce the risk of placing exact duplicates in different partitions, the notebook groups exact duplicate targets and similar thumbnail candidates before splitting.

The saved split is:

| Partition | Paired images | Saved groups |
|---|---:|---:|
| Train | 100 | 14 |
| Validation | 24 | 4 |
| Test | 20 | 4 |

The split is stored in `data/splits.json` and reused during the experiment.

The grouping reduces direct duplicate leakage, but it does not guarantee that all layouts or text passages are unique across partitions. Similar layouts and the same passages can still occur in more than one partition. Results should therefore be interpreted as performance on held-out page groups, not as proof of generalization to completely unseen document content.

### Image representation and training crops

- Images are converted to grayscale and represented with values in `[0, 1]`.
- Training uses aligned dirty/clean crops of **128 × 128 pixels** at native image resolution.
- In each epoch, each source gets one synthetic blur/noise recipe.
- Training crops are drawn from the following input sources:

| Input source | Sampling probability |
|---|---:|
| Supplied degraded images | 50% |
| Synthetic degradation | 45% |
| Clean inputs | 5% |

Synthetic recipes include blur plus noise, blur only, and noise only. Validation and test degradation recipes are fixed so that model comparisons use consistent inputs.

## Training procedure

The saved benchmark experiment used:

- Random seed: `42`.
- Epochs: `40` per model.
- Device: Apple Metal Performance Shaders (MPS).
- Matched model initialization and sampled data, using fixed seeds.
- The same optimizer, data split, crop construction, training schedule and loss for both models.
- The same architecture size: 6,361 trainable parameters per model.

The notebook trains both models and records their training history and evaluation metrics. Checkpoint selection uses **full-page validation Gradient MAE**. Validation is performed at epoch 1 and then every five epochs. The selected checkpoint is the one with the best validation Gradient MAE under this procedure.

Accelerator runs may not be bitwise deterministic even with fixed seeds. The reported experiment is a single-seed result, not a multi-seed estimate of variability.

## Inference and image restoration

The exported model is used to restore a full document image as follows:

1. Load the image and convert it to grayscale with values in `[0, 1]`.
2. Divide the image into overlapping **128 × 128** tiles.
3. Run each tile through the selected model.
4. Combine overlapping tile predictions by averaging the overlapping pixel values.
5. Use a tile stride of **96 pixels**.
6. Crop the reconstructed result back to the original image dimensions.
7. Return the restored image for display or download.

Overlapping tiles help avoid treating every patch as an isolated region and allow the output to be assembled into a full-page image.

At inference time, the models use the **latent mean** for deterministic output rather than sampling a new latent vector. This makes repeated restoration of the same input stable under the same model and runtime settings.

The app loads exported checkpoints and inference modules. It does not train or fine-tune the models when a user uploads an image.

## Evaluation methodology

The project uses two separate evaluation tracks because image similarity and successful text recognition are related but different goals.

### Image restoration benchmark

The image-quality benchmark uses **20 held-out paired Kaggle test pages**. Each page is evaluated under four degradation conditions, giving **80 page-condition observations per method**.

The following metrics compare each restored image against its clean target:

| Metric | What it measures | Preferred direction |
|---|---|---|
| **Gradient MAE** | Mean absolute difference between image-gradient information; used to assess edge/detail preservation | Lower |
| **PSNR** | Pixel reconstruction quality relative to the clean reference, expressed in decibels | Higher |
| **SSIM** | Similarity in image structure, contrast and luminance | Higher |
| **MSE** | Mean squared pixel difference between the restored image and clean target | Lower |
| **Pixel Text F1** | Overlap of dark text pixels between the restored image and clean target | Higher |

Pixel Text F1 is a pixel-level overlap measure. It is **not** an OCR character-recognition score and does not directly measure whether the words are transcribed correctly.

The 80 observations are not 80 independent source documents: the four degradation variants from the same page are correlated observations.

### OCR benchmark

A separate OCR experiment evaluates whether image restoration helps a text recognizer read the page. It uses:

- 30 generated report pages, each sized **768 × 1024** pixels.
- Varied font sizes, numbers and punctuation.
- Exact transcripts generated from the text used to render each page.
- Three degradation levels per page.
- English Tesseract OCR with `--psm 6` for every method.
- Identical text normalization across methods.

The OCR pages are not used for model training or checkpoint selection. Character Error Rate (CER) and Word Error Rate (WER) are calculated by pooling edit counts over the corresponding reference lengths.

| Metric | Meaning | Preferred direction |
|---|---|---|
| **CER** | Character-level substitutions, deletions and insertions relative to the reference text | Lower |
| **WER** | Word-level substitutions, deletions and insertions relative to the reference text | Lower |

The OCR benchmark also includes clean document images, degraded inputs and an Unsharp Masking result as comparison points. OCR on clean images is a reference measurement; even clean-image OCR can contain recognition errors on other datasets or documents.

## Experimental results

### Image restoration results

The following means are from the 20 held-out Kaggle pages under four degradation conditions, or 80 page-condition observations per method.

| Metric | Baseline VAE | Residual VAE | Better result |
|---|---:|---:|---|
| Gradient MAE ↓ | 0.05213 | **0.04724** | Residual VAE |
| PSNR ↑ | 19.14 dB | **20.91 dB** | Residual VAE |
| SSIM ↑ | 0.85730 | **0.87251** | Residual VAE |
| MSE ↓ | 0.01604 | **0.01389** | Residual VAE |
| Pixel Text F1 ↑ | 0.74067 | **0.76747** | Residual VAE |

The Residual VAE reduced mean Gradient MAE by approximately **9.4%** relative to the Baseline VAE. It also achieved better mean PSNR, SSIM, MSE and Pixel Text F1 in this benchmark.

The advantage was not identical for every degradation condition. Moderate and severe inputs included cases where the Residual VAE had worse Gradient MAE. The aggregate mean should not be interpreted as an improvement on every individual page or degradation type.

### OCR results

| Method | Character Error Rate ↓ | Word Error Rate ↓ |
|---|---:|---:|
| Clean reference | 0.00% | 0.00% |
| Degraded input | 7.67% | 17.23% |
| Unsharp masking | 24.19% | 27.30% |
| Baseline VAE | 6.42% | **18.86%** |
| Residual VAE | **5.92%** | 19.34% |

The Residual VAE achieved a lower aggregate CER than the Baseline VAE, but its WER was slightly higher. Therefore, the OCR evidence is **mixed**: the residual model improved character-level error in this benchmark, but did not improve word-level error.

This distinction matters because a model can produce images that are closer to the clean reference at the pixel level without necessarily improving OCR on every page.

## Streamlit application

The local Streamlit app provides an interactive interface for trying the exported models on document images.

### Main features

- Upload a PNG, JPEG, TIFF or BMP image, or select the exported validation example.
- Restore the document using the Baseline VAE and Residual VAE.
- Compare the original image with both restored outputs.
- Inspect the full page and use crop controls to examine character-level details.
- Run English OCR and compare text extracted from the original and restored versions.
- Download restored images and extracted OCR text separately.

The app supports single-block, automatic and sparse-page OCR layout modes. The benchmark itself uses the fixed `--psm 6` setting for all compared methods so that the OCR comparison is controlled.

### Runtime and input handling

- The app runs inference on **CPU** and loads the newest complete export under `results/<run>/export`.
- Each export must contain both model checkpoints and the Python modules specified in the checkpoint metadata.
- Maximum accepted input size: **12 megapixels**.
- For multipage TIFF files, only the first page is processed.
- Uploads use the existing model weights; they do not trigger training.
- Tesseract is required for OCR and must have the English language data (`eng`) installed.

For an arbitrary uploaded image, there is no clean reference image or exact transcript available. Therefore, the app can show restored outputs, OCR text and individual inference times, but it cannot calculate reference-based PSNR, SSIM, CER or WER for that upload.

Restoration and OCR can alter letters or numbers. Always verify important content against the original document.

## Environment setup

The verified local environment uses **Python 3.11.6** on **macOS arm64**. Reuse the project-local `.venv` when it is already present.

To create a new environment and install Python dependencies:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt   # notebooks + app; requirements.txt is the slim Streamlit Cloud list
```

Tesseract is installed separately from the Python `pytesseract` wrapper. On macOS:

```bash
brew install tesseract
tesseract --version
tesseract --list-langs
```

The language list must include `eng`. Tesseract 5.5.4 was verified locally.

To register a project-local Jupyter kernel if needed:

```bash
.venv/bin/python -m ipykernel install --prefix "$PWD/.venv" --name docrestore --display-name "Python (DocRestore)"
```

Place the extracted Kaggle dataset under `data/raw/` before running the training notebook. Dataset download and access rules are handled separately. Keep dataset credentials out of the repository.

## Run the application

From the project root, using the existing local environment:

```bash
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit. Upload a supported image or select the exported validation example, then click **Restore document** to compare the original and both model outputs.

The app loads the newest complete model export under `results/<run>/export`. See [`README_PHASE4.md`](README_PHASE4.md) for the expected export layout and app setup details.

## Reproduce the experiment

Launch Jupyter from the project root:

```bash
.venv/bin/jupyter lab
```

The main notebooks are:

- `notebooks/01_docrestore.ipynb` — experiment code.
- `notebooks/01_docrestore_final.ipynb` — executed notebook containing the saved run, figures, metrics and interpretation.

Run the notebook cells in order. Running either notebook creates a timestamped run and trains both models. The default experiment uses one seed and 40 epochs per model. Set `SMOKE_ONLY = True` for a one-epoch pipeline check; **smoke-test results are not benchmark results**.

The notebook workflow is:

1. Audit the paired pages and image dimensions.
2. Load and reuse the saved duplicate-aware split.
3. Build matched training crops for both models.
4. Apply supplied and synthetic degradation according to the configured sampling probabilities.
5. Train the Baseline VAE and Residual VAE with the same settings.
6. Select checkpoints using full-page validation Gradient MAE.
7. Evaluate the held-out image restoration benchmark.
8. Run the separate synthetic-page OCR benchmark.
9. Export checkpoints, metadata and inference modules.
10. Reload the exports and verify predictions and CPU inference in a fresh process.

The device selection prefers MPS, then CUDA, then CPU. Fixed seeds match model initialization and sampled data across the two models, although accelerator operations may not be bitwise deterministic.

Keep completed run folders when repeating an experiment. Once test results have been examined, further model or hyperparameter selection should use a new untouched evaluation set to avoid tuning against the test set.

## Project structure

```text
DocRestore/
├── app.py
├── docrestore_runtime.py
├── README.md
├── README_PHASE4.md
├── requirements.txt       # Streamlit Cloud (app only)
├── requirements-dev.txt   # full notebook environment
├── plan.md
├── notebooks/
│   ├── 01_docrestore.ipynb
│   └── 01_docrestore_final.ipynb
├── docs/
│   └── architecture_vae_vs_residual_vae.png
├── data/
│   ├── raw/
│   │   ├── train/
│   │   ├── train_cleaned/
│   │   └── test/
│   ├── manifests/
│   ├── splits.json
│   └── synthetic/<run>/
├── results/<run>/
│   ├── configuration and training history
│   ├── checkpoints and metrics
│   ├── figures
│   └── export/
├── checkpoints/
└── tests/
```

| Path | Purpose |
|---|---|
| `notebooks/01_docrestore.ipynb` | Experiment code used to train and evaluate the models |
| `notebooks/01_docrestore_final.ipynb` | Executed notebook with figures, metrics and interpretation |
| `app.py` | Streamlit comparison, OCR and download interface |
| `docrestore_runtime.py` | Export loading, image decoding, inference and OCR helpers |
| `data/manifests/` | Paired-page audit and fixed degradation records |
| `data/splits.json` | Saved page groups and train/validation/test split |
| `data/synthetic/<run>/` | OCR images, variants, transcripts and manifest |
| `results/<run>/` | Configuration, checkpoints, training history, metrics and figures |
| `results/<run>/export/` | Deployment checkpoints, model/inference modules and validation example |
| `checkpoints/` | Canonical selected checkpoints |
| `tests/` | Runtime and Streamlit application tests |
| `plan.md` | Experiment design and implementation decisions |

Raw images, generated assets, checkpoints, result folders and `.venv` are excluded from Git. Small audit and split manifests are tracked to support reproducibility.

## Tests

Run the test suite and check Python package dependencies from the project root:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m pip check
```

The tests load the local exports and exercise native-size restoration, supported image formats, PNG and text payloads, OCR layouts, invalid inputs and session-state changes. They require the saved model exports, local data and Tesseract.

Historical test results and remaining browser checks are recorded in [`PHASE4_TEST_REPORT.md`](PHASE4_TEST_REPORT.md).

## Limitations and interpretation

- The reported model comparison is a **single-seed experiment** on a relatively small paired dataset.
- The paired dataset contains repeated targets and reused text passages. Duplicate-aware grouping reduces direct duplication across partitions, but similar layouts and passages may still appear across partitions.
- The four degradation variants for one test page are correlated observations; they should not be treated as 80 independent documents.
- The residual model's aggregate image-quality advantage does not mean it wins on every page or degradation condition.
- OCR results are mixed: Residual VAE improves aggregate CER compared with Baseline VAE, while WER is slightly worse.
- The synthetic OCR benchmark uses generated report pages and controlled degradation. It does not establish OCR performance on arbitrary real-world scans.
- The 72 unpaired competition images have no clean targets and are used only for qualitative inspection.
- Arbitrary application uploads have no clean reference or exact transcript, so reference-based image metrics and OCR error rates cannot be calculated for them.
- Severe blur, missing strokes or information that is absent from the input may be impossible to recover reliably.
- The current scope excludes PDFs, handwriting and hosted deployment.
- OCR and restoration can change important content. Always verify critical names, numbers, dates and other text against the original scan.

The results support the conclusion that the residual output strategy improved the mean image reconstruction metrics in this experiment. They do **not** establish universal superiority or guarantee more accurate OCR on every document.
