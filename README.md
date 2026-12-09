# DocRestore

DocRestore compares two small variational autoencoders for cleaning printed document images. The baseline VAE reconstructs the whole image. The residual VAE predicts a correction to the degraded input. Both use the same architecture, 6,361 trainable parameters, training data, optimizer and loss.

Training and benchmarking are recorded in [the executed notebook](notebooks/01_docrestore_final.ipynb). A local Streamlit app loads the exported models for image restoration, OCR and downloads.

## Architecture
![Uploading image.png…]()


## Run the app

From the project root, using the existing local environment:

```bash
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

Upload a PNG, JPEG, TIFF or BMP image, or select the exported validation example. Click **Restore document** to compare the original with both models. The full-page viewer and crop controls help inspect character details. Restored images and English OCR text can be downloaded separately.

The app runs on CPU and loads the newest complete export under `results/<run>/export`. Each export needs both checkpoints and the Python modules named in their metadata. Trained weights and raw data are local files excluded from Git. See [the app setup guide](README_PHASE4.md) for the expected export layout.

Inputs are limited to 12 megapixels. For multipage TIFFs, only the first page is used. Restoration and OCR can change letters or numbers, so compare important text against the original. Uploads use existing weights and do not train the models.

## Results

The saved experiment used seed 42 and trained each model for 40 epochs on Apple MPS. Checkpoints were selected using full-page validation gradient MAE. The following means cover 20 held-out Kaggle pages under four degradation conditions, giving 80 page-condition observations per method.

| Metric | Baseline VAE | Residual VAE |
|---|---:|---:|
| Gradient MAE, lower is better | 0.05213 | 0.04724 |
| PSNR (dB), higher is better | 19.14 | 20.91 |
| SSIM, higher is better | 0.85730 | 0.87251 |
| MSE, lower is better | 0.01604 | 0.01389 |
| Pixel text F1, higher is better | 0.74067 | 0.76747 |

The residual model reduced mean gradient MAE by about 9.4%. Its advantage varied by degradation: moderate and severe inputs included cases with worse gradient MAE. Pixel text F1 measures dark-pixel overlap with the clean image; it does not measure recognized text.

A separate OCR benchmark used 30 generated document pages with exact transcripts and three degradation levels. All methods used English Tesseract with `--psm 6` and identical text normalization.

| Method | Character error rate | Word error rate |
|---|---:|---:|
| Clean reference | 0.00% | 0.00% |
| Degraded input | 7.67% | 17.23% |
| Unsharp masking | 24.19% | 27.30% |
| Baseline VAE | 6.42% | 18.86% |
| Residual VAE | 5.92% | 19.34% |

Residual restoration improved aggregate character error rate while increasing word error rate. The app keeps OCR from all three versions available for comparison. These are single-seed results on a small dataset and controlled synthetic OCR pages; they do not establish performance on arbitrary real scans.

## Dataset and split

The Kaggle Denoising Dirty Documents dataset contains 144 dirty/clean pairs and 72 competition images without clean targets. All paired images decode with matching dimensions. Raw files are under `data/raw/train/`, `data/raw/train_cleaned/` and `data/raw/test/`.

The paired clean targets contain 36 distinct images, each repeated four times, and reuse two text passages. The notebook groups exact duplicate targets and similar thumbnail candidates before splitting. The saved [split manifest](data/splits.json) contains:

| Partition | Paired images | Saved groups |
|---|---:|---:|
| Train | 100 | 14 |
| Validation | 24 | 4 |
| Test | 20 | 4 |

Groups stay within one partition, but similar layouts and the same passages can still occur across partitions. The benchmark therefore measures held-out layouts, with limited evidence about unseen document content. Degradation variants of one page are correlated observations. The 72 unpaired competition images are used for qualitative checks only.

## Reproduce the experiment

Launch Jupyter from the project root:

```bash
.venv/bin/jupyter lab
```

Read `notebooks/01_docrestore_final.ipynb` for the saved execution and interpretation. `notebooks/01_docrestore.ipynb` contains the experiment code. Running either notebook in order creates a timestamped run and trains both models; the default is one seed, 40 epochs per model. Set `SMOKE_ONLY = True` for a one-epoch pipeline check. Smoke results are not benchmark results.

The notebook audits the paired pages, reuses the saved split, builds matched training crops, trains both models, evaluates the image and OCR benchmarks, then exports checkpoints and inference modules. Device selection prefers MPS, then CUDA, then CPU. Fixed seeds match initialization and sampled data across models; accelerator runs may not be bitwise deterministic.

Images use grayscale values in `[0, 1]`. Training samples aligned 128 × 128 dirty/clean crops at native resolution. Each source gets one synthetic blur/noise recipe per epoch; crops are drawn from supplied degradation, synthetic degradation and clean inputs with probabilities 50%, 45% and 5%. Synthetic recipes mix blur plus noise, blur only and noise only. Validation and test recipes are fixed.

Both models minimize pixel MSE plus `0.001 × mean KL divergence`. Checkpoint selection uses full-page validation gradient MAE at epoch 1 and every five epochs. Inference averages overlapping 128 × 128 tiles at stride 96 and crops the result back to the original dimensions. Export checks compare reloaded predictions and run inference in a fresh CPU process.

The OCR pages are 768 × 1024 generated reports with varied font sizes, numbers and punctuation. Their transcripts come from the text used to render each page. They never enter model training or checkpoint selection. CER and WER pool edit counts over reference lengths; clean-image OCR is a reference measurement that may itself contain errors.

Keep completed run folders when repeating an experiment. Once test results have been examined, further model or hyperparameter selection needs a new untouched evaluation set.

## Project files

| Path | Contents |
|---|---|
| `notebooks/01_docrestore.ipynb` | Experiment code |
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

Raw images, generated assets, checkpoints, results and `.venv` are excluded from Git. Small audit and split manifests are tracked for reproduction.

## Environment setup

The verified local environment uses Python 3.11.6 on macOS arm64. Reuse `.venv` when present. To create a new environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Tesseract is installed separately from the `pytesseract` Python wrapper. On macOS:

```bash
brew install tesseract
tesseract --version
tesseract --list-langs
```

The language list must include `eng`. Tesseract 5.5.4 was verified locally. The app supports single-block, automatic and sparse page layouts; the benchmark keeps the same OCR settings for every method.

Register a project-local notebook kernel if needed:

```bash
.venv/bin/python -m ipykernel install --prefix "$PWD/.venv" --name docrestore --display-name "Python (DocRestore)"
```

Place the extracted Kaggle dataset under `data/raw/` before running the notebook. Dataset download and access rules are handled separately; credentials should stay out of the repository.

## Tests and limitations

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m pip check
```

Tests load the local exports and exercise native-size restoration, image formats, PNG/text payloads, OCR layouts, invalid inputs and session-state changes. They require the saved model exports, local data and Tesseract. Historical test results and remaining browser checks are recorded in [PHASE4_TEST_REPORT.md](PHASE4_TEST_REPORT.md).

Arbitrary uploads have no clean reference or transcript, so the app reports restorations, OCR and individual inference times without PSNR, SSIM, CER or WER. Severe blur and missing text may be unrecoverable. PDFs, handwriting and hosted deployment are outside the current scope.
