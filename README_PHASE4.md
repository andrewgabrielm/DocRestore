# DocRestore — Phase 4

Deploy the two validation-selected Phase 3 models as an interactive Streamlit application. No new training or dataset is needed.

## 1. Install

Extract the contents of this ZIP directly into your existing project root (the folder containing `data/`, `results/`, `notebooks/` and `.venv/`). The following new files should be alongside those folders:

```text
GENAI_CAC/
  app.py
  docrestore_runtime.py
  requirements-phase4.txt
  README_PHASE4.md
  results/phase3_20261126_184358_503503/export/
    baseline_vae.pt
    residual_vae.pt
    docrestore_model.py
    docrestore_inference.py
    reload_example.png
```

Module names can differ if the notebook preserved older source files; the app reads the correct names from checkpoint metadata. Keep the complete export together. Do not mix checkpoints from different runs. If an app.py already exists, back it up before extracting.

From the project root, in your Mac terminal:

```bash
.venv/bin/python -m pip check
# Install only if a required package is missing:
.venv/bin/python -m pip install -r requirements-phase4.txt
# Only if OCR is not installed yet:
brew install tesseract
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

Use the existing project-local `.venv`; it already supplies the required packages on the verified Mac. Tesseract is installed separately. Check English OCR with `tesseract --list-langs`. See `PHASE4_TEST_REPORT.md` for executed tests and remaining browser checks.

## 2. Verify the app

1. The newest complete export loads automatically: `phase3_20261126_184358_503503`, as recorded in the executed final notebook. Both models should load. There is no run selector or manual folder override. Keep complete exports under `results/<run>/export`; the older run is retained as a Phase 3 record.
2. Select the exported validation example and click Restore document. Check the three views and dimensions.
3. Under **View a full document**, select the original, Baseline VAE or Residual VAE. **Fit whole page** shows the complete page; **100%** and **200%** let you scroll through the full-resolution result. The viewer embeds the entire lossless PNG, including for wide images. The separate crop sliders still compare the same small region in all three versions. Download each restored PNG and confirm it opens.
4. Click Extract text from all three versions. Compare the three OCR tabs and download the extracted text. Try a different page layout if the text has columns.
5. Upload an actual degraded printed page. Verify the result is cleared when a new image is uploaded. Try a mildly degraded page and a difficult example.
6. Test a non-multiple-of-128 image, a small image and a transparent PNG; the shared notebook inference module handles white padding and overlap averaging. Application inference always runs on CPU. The Phase 3 training setup remains unchanged.
7. Capture screenshots for the Phase 4 college report: upload, side-by-side restoration, zoom, OCR comparison and downloads.

## 3. Flow

Upload -> EXIF correction / grayscale -> exact exported patch inference -> overlapping patch average -> crop to input size -> original/baseline/residual comparison -> optional English OCR -> downloads.

The frontend includes a **How to use DocRestore** guide before the upload control. It explains the project, how the two models differ, supported images, full-document viewing, OCR, page-layout choices and downloads. New users can keep the default sidebar settings and try the validation example first.

The sidebar's **OCR settings** also include an expanded **Guide to page layouts**, with examples for Single text block, Automatic page layout and Sparse text. It explains English OCR and when to extract text again after changing the layout.

## 4. Scope and limitations

- Raster input only (PNG/JPEG/TIFF/BMP; first frame for multipage images). Input size capped at 12 megapixels; larger images should be cropped or resized externally. No PDFs, authentication, database or cloud hosting.
- Loads only trusted local Phase 3 model/source exports. The ZIP does not include trained weights, which remain on the user's machine.
- No ground truth for arbitrary uploads, so no PSNR/SSIM/CER/WER is calculated in the app. OCR can worsen even when image quality improves. Always compare the original and restored text.
- Phase 3's saved results remain unchanged. App testing on the actual exported checkpoints and local Mac is necessary before claiming deployment success.
