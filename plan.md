# DocRestore — Full Implementation Plan (Phases 3 and 4)

**Status:** Full project implementation and execution in progress on 25 November 2026. The user requested completion after discussing the exploratory option. Models, patch/OCR pipelines, benchmarking, export checks and the local app are implemented; matched 40-epoch training over three seeds and final verification are running.

**Current execution decision:** Complete the remaining stages in order without another intermediate approval gate. Use an explicitly exploratory clean-image-group split (100 train / 20 validation / 24 test), retaining all four copies of an identical target in one partition. `data/splits.json` records this limited scope. The original strict-source diagnostic is preserved as `data/splits_strict.json`: independent-content generalization remains unproven. No new primary dataset, architecture or loss was substituted. This completion request supersedes the stop-after-each-step workflow below; the scientific limitations remain.

**Step 0 execution notes:** Python 3.11.6, MPS and CPU arithmetic checks, seeded reproducibility and Tesseract 5.5.4 with English language data passed. See `notebooks/01_docrestore.ipynb` and `results/environment*.json`. The existing Kaggle data remains at `data/denoising-dirty-documents/raw/`; it was not moved. The kernel is registered under `.venv` instead of the user-level Jupyter directory so setup remains project-local. No training or benchmark results are claimed.

**Step 1 execution notes:** All 144 paired and 72 unpaired images decode, with matching paired dimensions and no exclusions. Hashes identify only 36 distinct clean images, each repeated four times. Reviewed fonts/scales/crops repeat two textual content families, 72 pairs each. Three nonempty source-disjoint partitions are impossible; the blocked diagnostic remains in `data/splits_strict.json`. The active exploratory split and its limitation are recorded separately. Audit/EDA outputs, native alignment crops, descriptive original-input metrics and 576 fixed all-page degradation recipes are saved. Evaluation recipes are joined to the frozen active split by page ID. No raw image was changed.

**Execution order:** Kaggle dataset → notebook proof of concept → fair benchmarking → export/reload → Streamlit app. Complete one stage at a time; stop at each acceptance gate for review.

## 1. Scope and objective

Demonstrate that residual reconstruction improves document restoration compared with a conventional convolutional denoising VAE. First complete a reproducible Jupyter notebook, then deploy the exported models in a Streamlit application. Do not add foreground weighting, gradient losses, attention, GANs, gating or frequency-selective connections to the main models.

The earlier synthetic digit pilot motivates the approach but does not establish generalization to documents. Residual learning is established; describe the contribution as a task-specific structural modification, not a world-first algorithm.

## 2. Project structure

```text
DocRestore/
├── .venv/
├── notebooks/
│   └── 01_docrestore.ipynb
├── src/
│   ├── __init__.py
│   ├── model.py
│   └── inference.py        # extract from notebook after validation
├── data/
│   ├── raw/
│   │   ├── train/          # degraded Kaggle images
│   │   ├── train_cleaned/  # paired clean targets
│   │   └── test/           # unpaired competition images
│   ├── splits.json
│   ├── manifests/          # page and patch indices, degradation metadata
│   ├── synthetic/
│   │   ├── clean/
│   │   ├── degraded/
│   │   └── transcripts/
│   └── real_samples/
├── checkpoints/
│   ├── baseline_vae.pt
│   └── residual_vae.pt
├── results/
│   ├── metrics.csv
│   ├── training_history.csv
│   └── figures/
├── app.py                 # Phase 4 only
├── requirements.txt
├── README.md
└── plan.md
```

Keep experimentation in one notebook. Put the model class in `src/model.py` from the start (or extract it from the notebook without changing its behavior before exporting) so the application imports exactly the same class. Avoid duplicating the model definition. Use paths relative to the project root, including when running the notebook from its subdirectory. Keep generated data and large checkpoints out of Git unless intentionally distributed.

## 3. Phase 3 — Notebook implementation

### Step 0 — Environment and reproducibility

From the project root on macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch numpy pillow matplotlib pandas scikit-image pytesseract jupyter ipykernel streamlit
python -m ipykernel install --user --name docrestore --display-name "Python (DocRestore)"
brew install tesseract  # if not already installed and Homebrew is available
```

Use the `Python (DocRestore)` kernel in VS Code/Jupyter. MPS is for a compatible local Mac, not hosted Colab. Create a requirements file from tested direct dependencies (record exact versions after testing).

- Use a project-local `.venv` with PyTorch, NumPy, Pillow, Matplotlib, pandas, scikit-image, pytesseract and Jupyter/ipykernel. Add Streamlit in Phase 4 or install it now if convenient.
- Install the Tesseract executable separately (macOS: `brew install tesseract`), not just the Python wrapper. Verify `tesseract --version` and the English language data.
- Select MPS when available, CUDA otherwise, then CPU. Register the local environment as the notebook kernel.
- Record package versions, device, data seed and training seeds. Seed NumPy, Python and PyTorch. MPS results need not be bitwise deterministic.

Acceptance: notebook imports succeed; device is printed; OCR works on a clean sample.

### Step 1 — Acquire, audit and split the primary dataset

**Primary dataset:** [Kaggle Denoising Dirty Documents](https://www.kaggle.com/competitions/denoising-dirty-documents/data). The expected dataset has 144 paired training documents and 72 competition test images without supplied clean targets. Verify counts after extraction rather than hardcoding them. The user downloads the data manually (Kaggle login and competition rules may be required). Do not create or substitute a different dataset silently.

#### 1.1 Download and organize

1. Open the dataset page, accept its rules if requested, and download the files.
2. Extract the archives into `data/raw/train`, `data/raw/train_cleaned` and `data/raw/test`. Check for accidentally nested folders after extraction.
3. Locate the project root from the notebook, and verify all required directories exist. Leave raw images unchanged.
4. If using the Kaggle CLI instead, run `kaggle competitions download -c denoising-dirty-documents -p data/raw` after configuring your own Kaggle credentials, then extract the downloaded archives. Never commit API credentials or assume authentication is available.

#### 1.2 Pairing and EDA

- Match degraded and clean files by filename stem, not by list order. Reject duplicate stems and report unmatched filenames, unreadable files, and dimension mismatches. Check that each pair is spatially aligned; do not silently resize mismatched targets.
- Record a page manifest with `page_id`, relative degraded and clean paths, width, height, image mode, and source/group ID. Save as `data/manifests/pages.csv`.
- Display at least 6 matched pairs with native-resolution zoomed crops; inspect text, stains, background texture and blur. Count images, plot page sizes and estimate foreground fraction. Check clean targets for artifacts; inspect alignment visually.
- Compute degraded-to-clean PSNR, SSIM and gradient MAE on the aligned originals as a descriptive baseline. Do not use held-out results to tune the model.
- Inspect exact duplicate hashes and potential near-duplicates (e.g. thumbnails/perceptual hashes and manual review) of clean source pages. Group related pages or duplicate content together. Report any missing or invalid samples and how they are handled.

#### 1.3 Document-level split (before augmentation or patches)

Use seed 42. Target 100 train / 22 validation / 22 test paired pages if all 144 are valid and grouping permits. If duplicates or related pages require different counts, preserve group separation and report the actual split. Save `data/splits.json` with page IDs, group IDs and seed; reuse it for both models and all training seeds. Never split overlapping patches from the same page across partitions.

The 72 unpaired competition images are for qualitative evaluation only, not training or supervised metrics. Keep the locked test split out of hyperparameter/checkpoint selection. Do not resplit to obtain better results.

#### 1.4 Controlled degradations

Retain original Kaggle degraded/clean pairs. Add synthetic Gaussian blur and noise to the clean target pages to directly exercise the selected limitation of blurriness. Apply degradation at page level before patching so boundaries are realistic; retain the exact original clean target. Normalize to [0,1] for noise, clip to [0,1], and use consistent grayscale conversions.

| Variant | Proposed initial parameters | Purpose |
|---|---|---|
| Original Kaggle | As supplied | Background noise, stains and document artifacts |
| Mild blur/noise | blur sigma 0.5–1.0 px; noise std 0.01–0.02 | Light degradation |
| Moderate blur/noise | sigma 1.0–1.75 px; noise std 0.02–0.035 | Main restoration challenge |
| Severe blur/noise | sigma 1.75–2.5 px; noise std 0.035–0.05 | Stress test |
| Clean input | No added degradation | Check unnecessary corrections |

Starting training sampling mix: 50% original Kaggle degradation, 45% synthetic blur/noise, 5% clean inputs. Include blur-only and noise-only samples within the synthetic portion. These probabilities and ranges are starting assumptions; adjust only after training/validation inspection, before final test. Use a fixed, shared manifest or deterministic RNG keyed by seed, epoch, page ID and variant so both models receive identical augmentations and patch coordinates. Prefer caching a modest number of degraded pages or generating them deterministically when needed instead of storing all patches on disk.

For validation/test, predefine and freeze the original variant plus one reproducible mild, moderate and severe synthetic variant per page (fixed seed and parameters). Report each degradation category separately; optionally evaluate clean identity as a separate diagnostic. Do not count multiple variants of the same page as independent documents when calculating uncertainty. Save settings in `data/manifests/degradations.csv`.

**Acceptance:** paired count and exclusions documented, alignment checked, disjoint source groups, split saved, examples and EDA visible in notebook, fixed validation/test degradation metadata saved. Stop here for review before implementing training.

### Step 2 — Patch preprocessing and independent OCR test set

#### 2.1 Patch pipeline

- Convert to grayscale float32 in [0,1] (black=0, white=1); preserve native page resolution, do not resize whole pages to 128 x 128.
- Start with 128 x 128 patches. Use identical coordinates in degraded and clean pages, and pad the same boundaries on both. Use white padding consistently (or a documented alternative shared by training and inference).
- For the initial training run, sample about 20–40 patches per training page per epoch, approximately 2,000–4,000 samples total for 100 pages. Ensure a mix of text-rich and blank/background patches; optionally cap blank patches at roughly 20%, using a simple foreground fraction threshold on the clean target. Preserve some clean/background examples. Sample deterministically for each epoch and model. Do not discard any pixels during full-page evaluation.
- For validation/test full pages, tile with 128 x 128 patches and stride 96 (32 px overlap). Pad right/bottom to guarantee complete coverage. Include all patches, accumulate predictions and strictly positive overlap weights, divide by accumulated weights, and crop to original height/width. Use simple overlap averaging initially. Reuse identical tiling and blending in the app.
- Avoid materializing millions of patches in RAM; a Dataset with a page/coordinate manifest and small cache is sufficient. Keep DataLoader `num_workers=0` initially for straightforward macOS notebook execution. Return paired tensors `(degraded, clean)` with shape `[1,128,128]`; batched shape `[B,1,128,128]`. Batch size 32 (16 if memory constrained).
- Create `train_loader`, `val_loader` and `test_loader` (or deterministic page/patch iterators for evaluation). Use the complete stitched pages for main validation and test metrics, even if patch-level metrics are also recorded.
- Save reproducible patch sampling rules/indices. Check that paired images, dimensions, dtype, range and coordinates are correct. Display a training batch including text and background examples. Test tile/stitch identity with an unmodified page, odd image dimensions and pages smaller than one patch; all pixels must be covered.

#### 2.2 Independent synthetic OCR benchmark

Kaggle clean image targets support image metrics, but the dataset does not provide verified text transcripts. Generate **30 new synthetic printed documents** with exact text transcripts for a separate OCR generalization benchmark. Do not train on these documents or use them to tune weights, epochs, OCR settings or thresholds. If OCR configuration needs adjustment, create a separate small validation-only synthetic set.

- Use Pillow and available local fonts; render varied headings, paragraphs, words, numbers, punctuation and simple invoice/report layouts. Keep the scope to English printed text. Start with 768 x 1024 grayscale pages and readable font sizes (~18–32 px). Ensure no clipped text and preserve ground-truth reading order.
- Generate one clean page and fixed mild/moderate/severe degradation variants per source (90 degraded pages if all three variants are used); optionally include clean OCR reference. Use separate IDs/seeds from training. Save `data/synthetic/clean/`, `degraded/`, `transcripts/` and a manifest tying variants to their source page and exact transcript.
- Verify clean-image OCR on validation-only examples; record clean test OCR as a reference, not a guaranteed perfect upper bound. Use identical Tesseract language, page segmentation and normalization for all methods. No reference transcript should come from OCR of a clean image and be called ground truth.
- Unpaired actual scans and Kaggle competition test pages can be shown qualitatively. If independent verified transcripts are available for real scans, OCR CER/WER can be reported there too. Helsinki Deblur Challenge is optional external evaluation, outside the MVP.

| Dataset | Train | Validate | Test |
|---|---|---|---|
| Kaggle paired originals | 100 pages* | 22 pages* | 22 pages* |
| Controlled blur/noise of Kaggle clean targets | Same train sources | Same val sources, fixed variants | Same test sources, fixed variants |
| Independent synthetic OCR pages | No | No | 30 sources, fixed variants |
| Kaggle competition test | No | No | Qualitative only |
| Actual scans | No | No | Qualitative demo or verified-transcript OCR |

*Target split, subject to grouping and data audit.

**Acceptance:** loaders produce aligned tensors; tile/stitch identity passes; split isolation passes; visual examples and OCR manifests are ready. No training until this gate passes.

### Step 3 — Define both models

Reuse the fully convolutional architecture from the successful residual pilot. It accepts patch dimensions divisible by 4. No new layers are required to handle 128 x 128 patches.

| Layer | 128 x 128 patch output (C x H x W) |
|---|---|
| Input | 1 x 128 x 128 |
| Conv2d(1,16,3,2,1) + ReLU | 16 x 64 x 64 |
| Conv2d(16,32,3,2,1) + ReLU | 32 x 32 x 32 |
| Mean and log-variance heads, each Conv2d(32,4,1) | 4 x 32 x 32 each |
| Reparameterized latent z | 4 x 32 x 32 |
| ConvTranspose2d(4,16,4,2,1) + ReLU | 16 x 64 x 64 |
| ConvTranspose2d(16,1,4,2,1) | 1 x 128 x 128 |

The shared decoder emits logits r. Baseline output is `sigmoid(r)`. Residual output is `(degraded + tanh(r)).clamp(0, 1)`. Both use the same normalized objective: mean pixel MSE plus beta times mean Gaussian KL divergence. Sample z during training; use z=mu during evaluation and deployment. Retain the pilot log-variance clipping [-10,10].

Use a single `VAE(residual=False/True)` class. Do not apply sigmoid before the residual branch. Both models have 6,361 trainable parameters with this exact channel configuration. If capacity is inadequate on validation, increase it equally for both variants and record the decision; do not tune on the test set.

Acceptance: both models output the correct shape and range, have equal parameter counts, and produce finite loss/gradients on a small batch.

### Step 4 — Train and validate

- First smoke test: overfit a few patches, then run 1 epoch per model on a small dataset. Inspect images and loss before full training.
- Initial full configuration: Adam, learning rate 0.002, beta 0.001, 40 epochs, batch size 32. These are starting values from the digit pilot except for batch size, not validated document hyperparameters.
- Reset the same initial weights and shuffle order for both models per seed; use identical data, training budget, optimizer, preprocessing and KL weight. Log train loss, reconstruction MSE and raw KL separately. Evaluate deterministic reconstructions on the validation split.
- Save the best checkpoint for each model by a predeclared validation metric (e.g. full-page gradient MAE, lower is better). Use the same selection rule and evaluation frequency for both. Log validation PSNR/SSIM and text F1 as secondary metrics. Optionally use OCR CER on validation pages to select a common configuration, never test results.
- Start with one seed to establish concept; repeat the final configuration with three seeds (e.g. 42, 43, 44) for the reported comparison. Save individual seed results and checkpoints separately; select the deployment checkpoint using validation only.

Acceptance: loss is finite and reconstructions improve on validation; both models receive identical treatment. If improvements are weak, inspect convergence and patch resolution on validation rather than changing test data or claiming success.

### Step 5 — Full-page restoration

Restore a held-out validation page using both models, first displaying clean/degraded/baseline/residual images and zoomed text crops. Stitch overlapping patches into the original resolution. Extract text with Tesseract using fixed OCR settings. Keep the original degraded input available alongside all restorations.

Acceptance: notebook displays a complete restored page with no missing boundaries, and extracted text. The model should visibly preserve text rather than generate plausible replacement characters. Review errors even if metrics improve.

### Step 6 — Benchmark on locked test documents

Compare degraded input (no processing), unsharp masking (optional but useful, parameters fixed on validation), baseline VAE and residual VAE on the same test pages. Include clean target OCR as a reference ceiling/check, not a restoration method.

Use two separate quantitative benchmarks. Primary **image** endpoint on held-out Kaggle pairs: full-page gradient MAE (the selected bottleneck is detail loss); also report PSNR, SSIM and MSE. Primary **application** endpoint on the independent synthetic OCR set: character error rate (CER) against exact transcripts, using identical OCR configuration and text normalization for all methods. Include OCR WER as a secondary metric. Do not claim CER on Kaggle pages unless verified transcripts exist. Report total edits divided by total reference characters; also show per-page distributions. Secondary metrics: PSNR, SSIM (data_range=1), gradient MAE, foreground/background MAE, text pixel F1 (fixed 0.5 threshold), MSE and inference latency. CER measures text accuracy; F1 measures pixel overlap, not OCR. Use paired page-level metrics, results by degradation severity and mean/std across training seeds. Report latency on the same hardware and image size, using warm-ups and device synchronization; include end-to-end page processing latency separately from model-only latency if measured.

Latent-use diagnostic: compare correct posterior means with a fixed shuffled assignment across distinct patches of matching shape. Keep degraded input unchanged in the residual branch. Report change in reconstruction error; this is evidence of latent dependence, not proof that every latent element is active.

Minimum result figures: training/validation curves, full page comparison, zoomed text comparison, residual correction map (signed `restored - degraded`), metric comparison and OCR examples. Export numerical results and figures to `results/`.

Decision gate: a working model must improve over degraded input on practical metrics; a successful structural contribution should improve over the standard VAE on document fidelity and ideally CER, without unacceptable artifacts. If CER is unchanged or worse, report that honestly and analyze the trade-off; do not infer readability improvements solely from pixel metrics. Multiple seeds and real-world examples are needed before strong generalization claims.

### Step 7 — Export checkpoints and verify reload (mandatory)

Export both trained models as PyTorch state dictionaries plus configuration, not an entire pickled model object. Use the same model class in notebook and app.

```python
# Example for the selected validation checkpoint of the residual model
# model must already contain the selected weights, not necessarily the last epoch.
torch.save({
    'format_version': 1,
    'model_state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
    'config': {'residual': True, 'patch_size': 128, 'stride': 96,
               'in_channels': 1, 'latent_channels': 4,
               'encoder_channels': [16, 32], 'pixel_range': [0, 1]},
}, 'checkpoints/residual_vae.pt')
```

Export baseline with `residual=False` and its own weights. Resolve project-relative paths correctly from the notebook. If model configuration changes, update metadata and the loader together. Use the app's shared model class and CPU map location for loading; select MPS/CUDA/CPU afterward. For this fixed class, channel metadata should match the constructor's hardcoded architecture (or the constructor must explicitly accept these settings).

```python
checkpoint = torch.load(path, map_location='cpu', weights_only=True)
model = VAE(residual=checkpoint['config']['residual'])
model.load_state_dict(checkpoint['model_state_dict'], strict=True)
model = model.to(device).eval()
with torch.inference_mode():
    restored, _, _ = model(batch.to(device))
```

Use only trusted local checkpoints. Save a small metadata/results file with selected seed, epoch, beta, preprocessing and benchmark summary. Test a fresh model instance on the same held-out validation batch; check that restored images match the pre-export results within numerical tolerance on the same device, and verify CPU inference separately. The trained weights alone are not enough: the app needs the architecture and preprocessing too.

Acceptance: both `.pt` files exist, load successfully in a fresh process, and restore an unseen input without training. This is the Phase 3 handoff.

## 4. Phase 4 — End-to-end Streamlit application

Begin only once the notebook and export/reload checks are complete.

### Step 8 — Extract shared inference

Move tested grayscale conversion, patch tiling, stitching, checkpoint loading and deterministic inference into `src/inference.py`. Update notebook to use it or verify outputs are identical to notebook implementation. Expose a simple `restore_document(image, model, config, device)` function. Keep OCR separate or a small function in the same module. No training code in app. Use `st.cache_resource` to load both models once. Use CPU fallback, and limit upload size/pixel count to avoid excessive memory use.

### Step 9 — Build one-page demo

- Upload PNG/JPG of a degraded printed document (PDF support optional and not part of MVP).
- Show original image and both VAE reconstructions side by side; support zoomed crops or full-size previews so users can inspect strokes.
- Show OCR outputs for original, baseline and residual; show processing time. Display OCR confidence only if correctly computed and labeled, not as accuracy. Do not show CER/PSNR/SSIM for arbitrary uploads without reference data. Optionally show the offline benchmark in a separate section.
- Download restored PNG and extracted TXT. Preserve original dimensions. Provide a few sample documents for demonstrations.
- Show a short warning: restoration can alter text; verify important numbers and characters against original. Do not claim recovery of fully erased information.

### Step 10 — Demo and final checks

Run `streamlit run app.py` using the local `.venv`. Test a clean image, a blurry text page, an uneven/noisy scan, an odd-sized image, invalid upload and CPU-only execution. Check that both checkpoint types load correctly and no retraining happens. Check restored dimensions, download contents and OCR results. Demo locally first; hosted deployment is optional and would need packaging the checkpoints and Tesseract binary/language data.

Acceptance: upload → restoration → comparison → OCR → download works in a fresh app session with existing checkpoints.

## 5. Notebook order and milestones

1. Imports, configuration and device setup.
2. Kaggle acquisition, paired-image audit, EDA, grouped document split and controlled degradation.
3. Patch dataset, stitching checks and independent synthetic OCR benchmark generation.
4. Baseline and residual architecture; loss definition.
5. Smoke test and matched training.
6. Validation and full-page visual proof of concept.
7. Locked test benchmark, OCR and latent shuffling.
8. Save results, export weights and verify reload.

**First visual milestone:** paired degraded/clean Kaggle document examples in Step 1; first trained proof of concept in Step 4–5. **Phase 3 completion:** reproducible notebook, metrics, figures and two loadable checkpoints. **Phase 4 completion:** functional Streamlit demo using those same checkpoints.

## 6. Implementation rules

- Complete one step at a time; do not build the app before the notebook evidence is available.
- Keep the residual connection as the sole primary modification. Additional practical baselines do not alter the proposed model.
- Keep initial training small enough to run locally on MPS, then expand after validation if required.
- Never invent benchmark results. Clearly distinguish preliminary synthetic evidence, real-document evaluation and future hypotheses.
- Keep a README with exact environment, dataset acquisition/generation, notebook and application instructions. Record any deviations from the plan and why.


## 7. Step-by-step execution and deliverables

| Step | Deliverable | User review before continuing |
|---|---|---|
| 0 | `.venv`, kernel, requirements, device/OCR check | MPS or CPU works |
| 1 | Kaggle audit, EDA, `splits.json`, manifests | Counts, alignment, examples and split separation |
| 2 | Dataset/loader, stitch tests, independent OCR data | Tensor shapes, batch display and identity test |
| 3 | `src/model.py`, shape and parameter tests | Identical 6,361 parameters and finite loss |
| 4 | Smoke test, validation logs, selected checkpoints | Both models learn; no test tuning |
| 5 | Full-page proof of concept in notebook | Side-by-side pages, text zoom, correction map |
| 6 | Locked test results and figures | Compare baseline vs residual, report limitations |
| 7 | `baseline_vae.pt`, `residual_vae.pt`, reload checks | Both restored in fresh process with no retraining |
| 8 | Shared inference and OCR functions | Match notebook, CPU test |
| 9 | `app.py` | Upload, comparison, OCR and download |
| 10 | README, demo tests and results | End-to-end workflow confirmed |

**Notebook-first milestone:** after Steps 0–5, show the concept working on held-out document pages before spending effort on final test benchmarking or Streamlit UI. If it fails, use validation data to diagnose data alignment, patch seams, training convergence or capacity. Do not add another novelty or change the locked test set. Any capacity adjustment must apply equally to both models.

**Minimum files to carry into the app:** `src/model.py`, `src/inference.py`, both trusted `.pt` checkpoints, preprocessing metadata and the Python environment/OCR dependency. The app does not require the Kaggle dataset or notebook to be running. It must not retrain on uploads.

### Suggested notebook outputs

- Dataset audit summary and representative paired page figures.
- Patch batch visualization, including clean, degraded and background examples.
- Training and validation curves for both models (loss, MSE, raw KL, gradient MAE).
- Full-page comparisons with clean target, input, baseline and residual; signed correction map and zoomed text.
- Metrics table by degradation type, per-page metric CSV, OCR CER/WER table and latent-use diagnostic.
- Export/reload verification output and selected checkpoint metadata.

### Working instructions for an implementation assistant (e.g. Codex)

- Read `plan.md` and inspect existing files before each step. Treat the residual VAE as frozen scope. Make only changes required by the current step.
- Use the existing project-local `.venv`; do not install packages globally, create extra environments, or move raw data. Ask the user to download the dataset manually if it is missing.
- Maintain one main notebook, `notebooks/01_docrestore.ipynb`, with clear markdown sections, compact code and visible outputs. Put the shared model class in `src/model.py`; keep inference reusable. Do not create separate training notebooks for each model.
- Run small CPU/MPS smoke checks if available; do not claim training has completed if it has not. For expensive training, provide the exact notebook cells/command for the user to run locally. Record results only from actual execution.
- After each step, summarize changed files, tests/checks performed, observed results, outstanding blockers and what the user needs to run. Do not advance past a review gate without the user's instruction.
- Do not regenerate a working dataset or retrain successful checkpoints unnecessarily. Preserve previous runs and use clearly named experiment directories. Keep source/group splits frozen for final comparison. Save seeds and configurations.
- Do not rewrite Phase 2 or add new losses, extra skip connections, learned gating, attention or hybrid architectures unless the user explicitly changes the scope.

## 8. Current decisions and limitations

- The preliminary digit experiment motivates the structural change; it is not evidence of real-document OCR improvement. The full notebook experiment must establish that separately.
- Residual learning is an established technique. The contribution is a controlled task-specific adaptation and benchmark, not a claim of first invention.
- Initial patch size, sample budget, blur/noise ranges, training mix and hyperparameters are proposed settings and may need adjustment using validation only. Dataset counts and alignment must be confirmed after download.
- A single-seed notebook is adequate for the first proof of concept; repeat the final comparison across three seeds for stronger evidence. Report observed trade-offs even if the residual model does not win every metric.
- App MVP supports PNG/JPG, English printed text and local execution. PDF, handwriting, torn/missing text and hosted deployment are out of scope initially.
