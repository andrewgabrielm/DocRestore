# DocRestore app setup

The Streamlit app loads the two validation-selected models from the Phase 3 notebook. It runs restoration on CPU and needs no training session.

## Required files

Keep each complete model export under `results/<run>/export`. The latest local export has this layout:

```text
GENAI_CAC/
  app.py
  docrestore_runtime.py
  requirements-phase4.txt
  results/phase3_20261126_184358_503503/export/
    baseline_vae.pt
    residual_vae.pt
    docrestore_model.py
    docrestore_inference.py
    reload_example.png
```

The app loads the newest complete export automatically. Module filenames come from checkpoint metadata and may differ in older exports. Keep the checkpoints and corresponding Python modules together. Trained weights are excluded from Git and must be supplied locally. Only use trusted exports, since the app imports their Python source.

## Launch

From the project root, check the existing environment:

```bash
.venv/bin/python -m pip check
```

Install missing application dependencies if needed:

```bash
.venv/bin/python -m pip install -r requirements-phase4.txt
```

Tesseract is a separate executable. On macOS, install it if missing and check that the language list includes `eng`:

```bash
brew install tesseract
tesseract --list-langs
```

Start the app:

```bash
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

## Use and check the app

1. Select the exported validation example or upload a document image, then click **Restore document**. The comparison shows the original, Baseline VAE and Residual VAE at the input dimensions.
2. Under **View a full document**, choose a version. **Fit whole page** shows the complete page; **100%** and **200%** allow scrolling at native or doubled width. Crop sliders compare the same region in all three versions.
3. Download both restored PNGs and confirm they open at the original dimensions.
4. Click **Extract text from all three versions**, compare the OCR tabs and download the text. Select a page layout suited to the document, then extract again after changing it. The sidebar guide explains each layout.
5. Upload another image and confirm previous results clear. Try an odd-sized image, a small image and a transparent PNG as well as a difficult scan.

Image decoding applies EXIF orientation, composites transparency on white and converts to grayscale. Exported inference pads the page, averages overlapping patch predictions and crops back to the input size. The full-document viewer embeds the complete lossless PNG. OCR runs separately on the original and both restorations.

## Limits and verification

Supported inputs are PNG, JPEG, TIFF and BMP, up to 12 megapixels. Only the first frame of a multipage image is used. Crop or resize larger inputs before upload. PDF input and hosted deployment are outside the current scope.

Restoration can alter characters, and OCR may worsen even when the image looks cleaner. Compare names, numbers and other important text against the original. The app has no ground truth for arbitrary uploads, so it does not calculate PSNR, SSIM, CER or WER. Displayed inference times describe individual runs.

See [PHASE4_TEST_REPORT.md](PHASE4_TEST_REPORT.md) for recorded automated checks and browser interactions that still need manual verification.
