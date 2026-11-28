# DocRestore Phase 4 test report

Verified on **28 November 2026 (Asia/Kolkata)** using the existing project-local `.venv` on macOS arm64.

## Latest follow-up — OCR settings guide

Added an expanded **Guide to page layouts** directly under the sidebar's OCR settings. It explains English text recognition, when to choose Single text block, Automatic page layout or Sparse text, and how to extract text again after a layout change. It also explains that restored images stay unchanged and extracted text should be checked against the original.

Executed the existing startup and real OCR layout/download regression tests: **2 passed, 0 failures, 0 errors, 0 skips**. Real OCR succeeded at layouts 6, 3 and 11. See [guide verification summary](results/phase4_verification/ocr_guide_summary.json) and [test log](results/phase4_verification/ocr_guide_tests.log). This was a frontend text change; OCR configuration, restoration, runtime and models were unchanged.

## Follow-up — CPU-only application inference

Removed the inference-device selector and MPS detection from `app.py`. The application now uses a fixed CPU device for both model loading and restoration. The sidebar shows trained-model information and OCR settings. Phase 3 training, its MPS setup, trained weights and the shared runtime remain unchanged.

The updated frontend suite executed **16 tests: 16 passed, 0 failures, 0 errors, 0 skips**. The CPU regression simulated MPS availability and still verified that the actual cached model parameters were on CPU, the restoration call received `cpu`, and the input-state key recorded CPU. Full-document viewing, restoration, OCR, downloads and error handling also passed.

Evidence: [CPU-only test summary](results/phase4_verification/cpu_only_app_summary.json), [complete test log](results/phase4_verification/cpu_only_app_tests.log), [preservation check](results/phase4_verification/cpu_only_preservation.json). All 739 protected files remained unchanged. The earlier MPS comparisons below are historical verification results; the application no longer offers MPS inference.

## Follow-up — automatic model selection

Removed the **Phase 3 run** dropdown and manual export-folder controls. The app now automatically loads the newest complete export under `results/`; currently this is `phase3_20261126_184358_503503/export`. Earlier exports remain preserved as experiment records. If no complete export exists, the app shows a clear warning and clears old results.

The updated frontend suite executed **16 tests: 16 passed, 0 failures, 0 errors, 0 skips**, including MPS. Startup tests verified that run/folder controls are absent and the actual input state uses the newest export. Automatic export changes cleared previous results, and missing/incomplete export paths produced the expected warning/error. Existing restoration, full-document viewing, OCR and download tests also passed.

Evidence: [host test summary](results/phase4_verification/automatic_export_host_summary.json), [complete host log](results/phase4_verification/automatic_export_host_tests.log), [preservation check](results/phase4_verification/automatic_export_preservation.json). All 739 protected files remained unchanged. Runtime/model code was unchanged; runtime tests were not repeated for this UI simplification. The earlier sections below record previous UI versions and their executed tests.

## Frontend follow-up — full results and clear instructions

Implemented the two requested frontend changes after the initial verification:

- **View a full document:** choose Original, Baseline VAE or Residual VAE. **Fit whole page** displays the complete page; **100%** and **200%** use the native image width or twice that width, with a scrollable region. The viewer embeds the complete lossless PNG, so large images are not downsampled by Streamlit's normal preview pipeline. Existing comparison crops and downloads remain available.
- **How to use DocRestore:** visible before any upload, with a plain-language project/model explanation and instructions for choosing an image or sample, restoring, viewing the full result, OCR, page layouts and downloads.

The updated frontend suite executed **16 tests: 16 passed, 0 failures, 0 errors, 0 skips**, including real MPS selection/restoration. See [frontend host summary](results/phase4_verification/frontend_host_summary.json) and [frontend host test log](results/phase4_verification/frontend_host_tests.log). Existing runtime/model code did not change, so the earlier 16 runtime tests were not repeated for this presentation-only change.

| Follow-up check | Expected | Actual | Status |
|---|---|---|---|
| Instructions before upload | Clear project and workflow guidance available immediately | Guide rendered before any input or restoration; no premature viewer | PASS |
| Full document and zoom | Entire PNG for all three versions in every view mode | Decoded embedded PNGs matched every pixel and native dimensions; fit/100%/200% styles verified | PASS |
| Wide input | No viewer cropping or payload downsampling | All three versions of a 1601 × 129 image preserved their complete native-size PNGs, including both page edges | PASS |
| View changes | Keep restoration and extracted text | Version/size changes preserved image arrays, inference timings and real OCR results | PASS |
| Existing app flows | Upload, restoration, crop, OCR, errors, downloads and MPS still work | All existing frontend regression tests passed on the host | PASS |
| Model and Phase 3 preservation | No scientific or data changes | All 739 protected file hashes still matched | PASS |

Browser rendering and actual pointer/keyboard scrolling remain manual checks; HTML/payload assertions do not substitute for browser interaction. Also verify that the whole-page fit remains readable at different viewport sizes. No inference configuration, trained weights or experimental results changed.

## Initial verification result

**29 automated tests passed, 0 failures, 0 errors, 0 skips** in the final host run (13 Streamlit AppTest tests and 16 runtime tests). CPU and Apple MPS inference both executed successfully. A separate local Streamlit HTTP smoke check passed. Browser appearance, native file selection and downloads saved by a browser remain **NOT EXECUTED** because the browser automation host was unavailable.

No training, package installation, architecture change, weight change, preprocessing change or Phase 3 benchmark rerun was performed. `docrestore_runtime.py` required no changes. All 739 protected files matched their pre-test SHA-256 hashes after testing and cleanup.

Final results: [automated test summary](results/phase4_verification/automated_test_summary.json), [complete test log](results/phase4_verification/automated_tests.log), [runtime evidence](results/phase4_verification/runtime_evidence.json), [HTTP evidence](results/phase4_verification/server_evidence.json), [preservation evidence](results/phase4_verification/preservation_evidence.json).

## Existing artifacts located

The executed `notebooks/01_docrestore_final.ipynb` records this complete export:

```text
results/phase3_20261126_184358_503503/export/
  baseline_vae.pt
  residual_vae.pt
  docrestore_model.py
  docrestore_inference.py
  reload_example.png
```

Both selected models have seed **42**, epoch **40**, and exactly **6,361 total and trainable parameters each**. Checkpoint metadata specifies grayscale input, pixel range `[0, 1]`, patch size **128**, stride **96**, one input channel, latent channels **4**, encoder channels **[16, 32]**. These settings were preserved.

Also verified:

- `results/phase3_20261125_225728_849556/export/`: complete earlier bundle using `model.py` and `inference.py`. Both models loaded and restored its validation example on CPU.
- `checkpoints/baseline_vae.pt` and `checkpoints/residual_vae.pt`: both loaded with `weights_only=True`; every state tensor, configuration, selected epoch and seed matched the loaded earlier export. Canonical checkpoint bytes also match that earlier export.
- Both complete runs contain identical trained state tensors; their exported module names and checkpoint metadata differ. The application now defaults to the newest complete export, matching the executed final notebook.
- Actual unseen competition inputs are directly under `data/raw/test/`: **72 PNGs**. No data relocation was needed.
- `results/phase3_20261126_183347_690363/` contains a configuration record without a complete export; it is excluded from the application's run selector.

The final notebook's narrative deployment paragraph still names the older export, while its execution output names the newer one. The notebook and other Phase 3 records were retained unchanged; this report and `README_PHASE4.md` identify the actual final handoff.

## Stage 1 — Environment verification

| Test | Expected | Actual | Status |
|---|---|---|---|
| Python environment | Existing project `.venv` | Python 3.11.6; `sys.prefix` resolves to this project's `.venv` | PASS |
| Dependency consistency | No broken requirements | `.venv/bin/python -m pip check`: `No broken requirements found` | PASS |
| Streamlit | Importable and able to serve app | Version 1.67.0; AppTest and HTTP server checks succeeded | PASS |
| Tesseract | Executable and English data | `/opt/homebrew/bin/tesseract`, version 5.5.4; languages `eng`, `osd`; actual OCR succeeded | PASS |
| CPU | Arithmetic and model inference work | Arithmetic, both models, validation examples and all 72 unseen inputs succeeded | PASS |
| Apple MPS | Detect support and execute when available | Built and available on host; tensor arithmetic, both model restorations and app device selection succeeded | PASS |

Verified package versions: torch 2.15.0, NumPy 2.4.6, Pillow 13.0.0, pytesseract 0.3.13, matplotlib 3.11.2, pandas 3.1.1, scikit-image 0.26.0, SciPy 1.17.1, Jupyter 1.1.1 and ipykernel 7.4.0. CUDA was unavailable on this Mac; it is not an application device option.

The execution sandbox hid MPS and blocked localhost socket binding. Initial sandbox suites correctly skipped MPS; the final suite ran outside the sandbox and executed both MPS tests with **no skips**. No dependencies were missing, so nothing was installed.

## Stages 2–4 — Executed runtime tests

Reusable suite: [tests/test_phase4_runtime.py](tests/test_phase4_runtime.py). Each row below corresponds to an executed test method.

| Test | Expected | Actual | Status |
|---|---|---|---|
| Environment | Local Python, required packages and English OCR present | Verified as above | PASS |
| Both complete exports | Strict trained-state loading, eval mode, equal parameter count | Four model instances loaded; exact saved tensor equality; 6,361 trainable parameters each | PASS |
| Exported validation examples | Both models return finite native-size output | Both bundles restored their 540 × 258 example | PASS |
| All unseen competition images | Every image restores with both models | All 72 images restored on CPU; dimensions preserved; finite uint8 output | PASS |
| Small/odd dimensions and repeatability | No boundary loss; deterministic CPU output | Shapes 1 × 1, 31 × 53, 129 × 197, 257 × 321 passed repeated inference | PASS |
| Exported tiling/stitching | All pixels covered without distortion | Identity-model output agreed within 1e-7 for both exported inference modules, including small/odd shapes | PASS |
| Image decoding | Supported formats, EXIF, transparency and first-frame behavior | PNG/JPEG/TIFF/BMP decoded; EXIF rotation applied; transparent pixels became white; first TIFF frame used | PASS |
| Invalid/oversized image and PNG roundtrip | Reject bad input and >12 MP; lossless PNG | Invalid bytes and 4001 × 3000 image rejected; PNG pixel roundtrip exact | PASS |
| English OCR | Three images independently processed at each supported layout | Real Tesseract calls succeeded for original/baseline/residual at PSM 6, 3 and 11 | PASS |
| Invalid export/module paths | Friendly runtime exceptions | Missing checkpoints and invalid module filenames rejected | PASS |
| Smoke/config mismatch | Reject unsuitable checkpoint metadata | Smoke weights and differing stride rejected using temporary copies only | PASS |
| Invalid inference output | Reject wrong shape and nonfinite output | Deliberately injected wrong-size and NaN arrays rejected | PASS |
| MPS inference and CPU agreement | Both models restore validation and unseen pages | Validation example plus `1.png` and `10.png` succeeded; maximum CPU/MPS difference was 1 on uint8 scale for each model | PASS |
| Clean and saved blurred/noisy inputs | Native-size finite restorations | Heldout clean `data/raw/train_cleaned/102.png` and saved `ocr_000_moderate.png` restored with both models | PASS |
| Direct export equivalence | Runtime preserves exported inference behavior | Exact equality after documented uint8 conversion for both models | PASS |
| Canonical checkpoints | Actual canonical states load and match trusted exports | Both loaded; all state tensors and configuration matched the earlier export | PASS |

The moderate synthetic input was read from the existing final-run OCR dataset and manifest, with saved blur sigma 1.0555936222250328 and noise 0.03150051293052293; it was not regenerated. Testing checks functional restoration, not reference-based quality on unpaired images.

Representative original/baseline/residual PNGs were saved under [results/phase4_verification/restored/](results/phase4_verification/restored/), including both validation exports and the first three competition inputs. The saved validation PNGs were visually inspected: background shading decreases, but distorted strokes and residual artifacts remain. This does not establish OCR accuracy improvement.

## Executed application tests

Reusable suite: [tests/test_phase4_app.py](tests/test_phase4_app.py), using Streamlit's installed AppTest against the existing `app.py` and real weights. Error-path tests explicitly inject failures; successful restoration and OCR tests use real inference and Tesseract.

| Test | Expected | Actual | Status |
|---|---|---|---|
| Startup/default run | Load final bundle; default CPU; wait for input | Newest complete export loaded, correct success state, no premature downloads | PASS |
| Validation restoration/downloads | Three comparison images and valid restored PNGs | Six image elements including crops; both download PNGs decoded exactly to restored arrays; download reruns retained output | PASS |
| Zoom | Identical coordinates in all views | Both sliders exercised; displayed crops matched independently selected expected regions after Streamlit preview JPEG encoding | PASS |
| OCR/layout/downloads | Three OCR tabs; fresh text for each layout; valid TXT | Real PSM 6/3/11 extraction succeeded; changed layout hid old text; UTF-8 download bytes matched OCR results | PASS |
| Unseen uploads | Native resolution; changed input clears old output | Two real test files uploaded and restored; switching input cleared restoration/OCR/downloads | PASS |
| Removed upload/reupload | No old results after removing/reusing same file | Session output cleared; identical reupload required Restore again | PASS |
| Invalid upload | Error without stale output | Error displayed; old state cleared; valid reupload did not revive previous result | PASS |
| Small transparent upload | White background, native dimensions, usable UI | 19 × 13 input restored with both models; white compositing correct; no unnecessary crop sliders | PASS |
| Export selector/manual path | Load selected complete bundle; clear old result | Both run selection and manual folder loading succeeded | PASS |
| Missing/incomplete export | Clear error/warning and old output | Both paths stopped cleanly and removed previous results | PASS |
| Failed restoration retry | Error without previous successful result | Injected failure displayed; restoration/OCR/downloads cleared | PASS |
| Failed OCR retry | Error without previous text; preserve images | Injected failure displayed; old OCR removed; restoration retained | PASS |
| MPS selection/device switch | MPS works; device changes clear old results | Actual app MPS restoration succeeded with ≤1 uint8 difference from CPU; returning to CPU cleared state and restored successfully | PASS |

Separate server smoke test launched the exact existing app, received HTTP **200 / `ok`** from `/_stcore/health` and HTTP **200** with Streamlit HTML from `/`, then stopped the test server. HTTP health alone is not a browser end-to-end test.

## Errors encountered and focused fixes

1. **Stale upload state:** previously, removing an upload or supplying an invalid image stopped before invalidating restoration/OCR. Reuploading identical bytes could revive old output. Added a small `clear_outputs()` helper and called it before stopping for missing/invalid input and invalid export/model loading. Regression tests passed.
2. **Failed retry retained success:** restoration and OCR retries could leave prior successful output after failure. The relevant previous result is now cleared before each attempt. Injected-error regression tests passed.
3. **Stale default export:** app/manual-folder defaults and Phase 4 instructions named the earlier run. The app now selects the newest complete export; README names the actual executed final bundle. Both old and final bundles remain selectable and untouched. Startup and selector regression tests passed.
4. **Sandbox restrictions:** local server initially raised `PermissionError: [Errno 1] Operation not permitted`; MPS was unavailable there. Host-access reruns passed. This required no application change.
5. **Test assertion correction:** early crop assertions compared compressed JPEG previews with raw arrays and differed by 1–2 grayscale values. The tests now compare the expected crop with the matching JPEG encoding; PNG download comparisons remain exactly lossless. This was a test correction, not an application defect.
6. **Nonblocking warnings:** pip reported its user cache was unwritable; AppTest emitted a bare-context warning; Streamlit warned that `use_container_width` is deprecated. These did not fail verification. The existing image API was retained for compatibility with the declared Streamlit ≥1.42 requirement.
7. **Browser automation unavailable:** attempting to open the local page returned `The browser access host is unavailable`. No browser visual or filesystem-download test is claimed as passed.

Nonblocking warnings were also observed: Streamlit's existing `use_container_width` image argument is deprecated, AppTest reports a missing `ScriptRunContext` in its bare test context, and pip disabled its inaccessible user cache. These did not cause test failures. The image argument was retained to preserve the declared Streamlit ≥1.42 compatibility; a future Streamlit upgrade should review that deprecation.

Changed existing files: `app.py`, `README_PHASE4.md`. Added: this report, two reusable test files, and Phase 4 verification evidence. Models, exported inference modules, checkpoint metadata, preprocessing configuration, notebooks, Phase 3 numerical results and original requirements were unchanged.

## Cleanup and preservation

Removed two `.DS_Store` files, generated `__pycache__` directories outside `.venv` (seven bytecode files total), and the empty `figures/` directory inside the incomplete configuration-only run. Exact paths are in [cleanup.json](results/phase4_verification/cleanup.json).

Retained the existing `.venv`, final notebook, earlier Phase 3 notebook, both completed experiment runs, canonical checkpoints, raw data, synthetic benchmark datasets, manifests and the configuration-only run's `config.json`. These support Phase 3 provenance or reproduction; deleting them would conflict with preserving the experiment. Their 739 non-cache files were hash-checked with **zero changes and zero missing files**.

## Remaining manual browser tests — NOT EXECUTED

1. Open the app in a local browser. Check the three-column layout, image readability and zoom region at desktop and narrow viewport sizes; capture screenshots if needed.
2. Use the native file picker and drag-and-drop to upload a real document. Server-side upload handling was tested, but browser gestures were not.
3. Download and open both restored PNGs and all three OCR text files through the browser. Confirm saved filenames (`baseline_restored.png`, `residual_restored.png`, and `{original,baseline,residual}_ocr.txt`) and content. Payload bytes were automatically verified; browser persistence was not.
4. Exercise mouse/keyboard controls, browser zoom, fresh-page loading and browser refresh. AppTest reruns and state changes passed, but browser rendering and interaction remain unverified.

## Exact launch and test commands

From Terminal on the local Mac:

```bash
cd /Users/andrew/Documents/Projects/GENAI_CAC
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501`. Select the exported validation example or upload an image, then click **Restore document**. Use **Extract text from all three versions** for OCR. Stop the server with Ctrl+C. The verification server was stopped after testing.

Headless launch equivalent used for the HTTP check:

```bash
.venv/bin/python -m streamlit run app.py --server.headless true --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Reusable automated checks, without creating an environment or retraining:

```bash
.venv/bin/python -m pip check
.venv/bin/python -m unittest discover -s tests -p 'test_phase4_runtime.py' -v
.venv/bin/python -m unittest discover -s tests -p 'test_phase4_app.py' -v
.venv/bin/python -m unittest discover -s tests -p 'test_phase4_*.py' -v
```

The shared-runtime MPS diagnostic skips automatically if unavailable to the running process. It is retained from the initial verification; application inference always uses CPU. The initial combined suite used host GPU access and had no skips; its complete output is retained in `automated_tests.log`. The current frontend suite has no MPS-dependent tests or skips.
