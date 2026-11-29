# DocRestore Phase 4 test report

Verification recorded on 28 November 2026 (Asia/Kolkata), using the project-local `.venv` on macOS arm64.

The current app selects the newest complete export automatically and runs inference on CPU. The initial app also offered export and device selectors. Tests involving those controls and MPS below describe that earlier version.

## Verification history

| Version checked | Tests passed | Evidence |
|---|---:|---|
| Initial runtime and app | 29 (16 runtime, 13 app), no skips | [Summary](results/phase4_verification/automated_test_summary.json), [log](results/phase4_verification/automated_tests.log), [runtime records](results/phase4_verification/runtime_evidence.json) |
| Full-document viewer and instructions | 16 app tests, including MPS, no skips | [Summary](results/phase4_verification/frontend_host_summary.json), [log](results/phase4_verification/frontend_host_tests.log) |
| Automatic export selection | 16 app tests, including MPS, no skips | [Summary](results/phase4_verification/automatic_export_host_summary.json), [log](results/phase4_verification/automatic_export_host_tests.log), [file hashes](results/phase4_verification/automatic_export_preservation.json) |
| CPU-only app | 16 app tests, no skips | [Summary](results/phase4_verification/cpu_only_app_summary.json), [log](results/phase4_verification/cpu_only_app_tests.log), [file hashes](results/phase4_verification/cpu_only_preservation.json) |
| OCR settings guide | 2 focused startup and OCR tests, no skips | [Summary](results/phase4_verification/ocr_guide_summary.json), [log](results/phase4_verification/ocr_guide_tests.log) |

All recorded suites had zero failures and errors. The later changes affected the frontend, so the 16 runtime tests were not repeated for each one.

The full-document viewer checks decoded every embedded PNG and compared its pixels and dimensions with the restored arrays. Fit, 100% and 200% styles passed, including all three versions of a 1601 × 129 image. Changing the viewer preserved restoration arrays, timings and OCR results. Instructions appeared before upload. The CPU regression simulated MPS availability and verified CPU model parameters, restoration calls and session keys. The OCR guide checks ran real Tesseract at layouts 6, 3 and 11.

The initial HTTP smoke test returned HTTP 200 with `ok` from `/_stcore/health` and Streamlit HTML from `/`; the server was then stopped. See [HTTP evidence](results/phase4_verification/server_evidence.json). Browser appearance, native upload gestures, scrolling and downloads saved by a browser were not tested because the browser automation host was unavailable.

## Models and data

The executed final notebook exports:

```text
results/phase3_20261126_184358_503503/export/
  baseline_vae.pt
  residual_vae.pt
  docrestore_model.py
  docrestore_inference.py
  reload_example.png
```

Both selected checkpoints use seed 42 and epoch 40, with 6,361 total and trainable parameters each. Metadata specifies grayscale input, pixel range `[0, 1]`, patch size 128, stride 96, one input channel, four latent channels and encoder channels `[16, 32]`.

The earlier complete export at `results/phase3_20261125_225728_849556/export/` uses `model.py` and `inference.py`. Both bundles loaded and restored their validation examples on CPU. Their trained state tensors are identical; module names and checkpoint metadata differ. Canonical `checkpoints/baseline_vae.pt` and `checkpoints/residual_vae.pt` match the earlier export, including its checkpoint bytes. Strict loading used `weights_only=True`.

The 72 unpaired competition PNGs are under `data/raw/test/`. The configuration-only run `results/phase3_20261126_183347_690363/` has no complete export and is excluded from discovery.

## Environment

All checks below passed during the original host verification.

| Check | Recorded result |
|---|---|
| Python environment | Python 3.11.6; `sys.prefix` resolves to this project's `.venv` |
| Dependency consistency | `.venv/bin/python -m pip check`: `No broken requirements found` |
| Streamlit | Version 1.67.0; AppTest and HTTP server checks succeeded |
| Tesseract | `/opt/homebrew/bin/tesseract`, version 5.5.4; languages `eng`, `osd`; actual OCR succeeded |
| CPU | Arithmetic, both models, validation examples and all 72 unseen inputs succeeded |
| Apple MPS | Built and available on host; tensor arithmetic, both model restorations and app device selection succeeded |

Verified versions were torch 2.15.0, NumPy 2.4.6, Pillow 13.0.0, Streamlit 1.67.0, pytesseract 0.3.13, matplotlib 3.11.2, pandas 3.1.1, scikit-image 0.26.0, SciPy 1.17.1, Jupyter 1.1.1 and ipykernel 7.4.0. CUDA was unavailable. No packages were installed during verification.

The execution sandbox hid MPS and blocked localhost socket binding. Initial sandbox runs skipped MPS; the original host run executed both MPS tests without skips. Application inference now always uses CPU; the shared runtime retains an optional MPS diagnostic.

## Runtime tests

All 16 tests in [tests/test_phase4_runtime.py](tests/test_phase4_runtime.py) passed during the original host run.

| Check | Recorded result |
|---|---|
| Environment | Verified as above |
| Both complete exports | Four model instances loaded; exact saved tensor equality; 6,361 trainable parameters each |
| Exported validation examples | Both bundles restored their 540 × 258 example |
| All unseen competition images | All 72 images restored on CPU; dimensions preserved; finite uint8 output |
| Small/odd dimensions and repeatability | Shapes 1 × 1, 31 × 53, 129 × 197, 257 × 321 passed repeated inference |
| Exported tiling/stitching | Identity-model output agreed within 1e-7 for both exported inference modules, including small/odd shapes |
| Image decoding | PNG/JPEG/TIFF/BMP decoded; EXIF rotation applied; transparent pixels became white; first TIFF frame used |
| Invalid/oversized image and PNG roundtrip | Invalid bytes and 4001 × 3000 image rejected; PNG pixel roundtrip exact |
| English OCR | Real Tesseract calls succeeded for original/baseline/residual at PSM 6, 3 and 11 |
| Invalid export/module paths | Missing checkpoints and invalid module filenames rejected |
| Smoke/config mismatch | Smoke weights and differing stride rejected using temporary copies only |
| Invalid inference output | Deliberately injected wrong-size and NaN arrays rejected |
| MPS inference and CPU agreement | Validation example plus `1.png` and `10.png` succeeded; maximum CPU/MPS difference was 1 on uint8 scale for each model |
| Clean and saved blurred/noisy inputs | Heldout clean `data/raw/train_cleaned/102.png` and saved `ocr_000_moderate.png` restored with both models |
| Direct export equivalence | Exact equality after documented uint8 conversion for both models |
| Canonical checkpoints | Both loaded; all state tensors and configuration matched the earlier export |

The moderate synthetic input came from the saved final-run OCR manifest, with blur sigma 1.0555936222250328 and noise 0.03150051293052293. It was not regenerated. Tests of unpaired inputs establish functional restoration, not reference-based quality.

Representative original/baseline/residual PNGs are under [results/phase4_verification/restored/](results/phase4_verification/restored/), covering both validation exports and the first three competition inputs. Visual inspection found reduced background shading alongside distorted strokes and residual artifacts. Those images do not establish an OCR accuracy gain.

## Original application tests

These 13 checks used Streamlit AppTest with real weights and Tesseract; the reusable suite is [tests/test_phase4_app.py](tests/test_phase4_app.py). Error-path tests injected failures. Export-selector and MPS-selection checks refer to the initial interface, whose controls were later removed.

| Check | Recorded result |
|---|---|
| Startup/default run | Newest complete export loaded, correct success state, no premature downloads |
| Validation restoration/downloads | Six image elements including crops; both download PNGs decoded exactly to restored arrays; download reruns retained output |
| Zoom | Both sliders exercised; displayed crops matched independently selected expected regions after Streamlit preview JPEG encoding |
| OCR/layout/downloads | Real PSM 6/3/11 extraction succeeded; changed layout hid old text; UTF-8 download bytes matched OCR results |
| Unseen uploads | Two real test files uploaded and restored; switching input cleared restoration/OCR/downloads |
| Removed upload/reupload | Session output cleared; identical reupload required Restore again |
| Invalid upload | Error displayed; old state cleared; valid reupload did not revive previous result |
| Small transparent upload | 19 × 13 input restored with both models; white compositing correct; no unnecessary crop sliders |
| Export selector/manual path | Both run selection and manual folder loading succeeded |
| Missing/incomplete export | Both paths stopped cleanly and removed previous results |
| Failed restoration retry | Injected failure displayed; restoration/OCR/downloads cleared |
| Failed OCR retry | Injected failure displayed; old OCR removed; restoration retained |
| MPS selection/device switch | Actual app MPS restoration succeeded with ≤1 uint8 difference from CPU; returning to CPU cleared state and restored successfully |

The later automatic-export suite verified that manual controls were absent, the newest complete export was used, and export changes cleared previous results. Missing and incomplete exports stopped with the expected warning or error. The CPU-only suite retained restoration, viewer, OCR, downloads and error-path coverage.

## Fixes and test limitations

Removing an upload, supplying an invalid image or failing a retry previously left old results in session state. The app now clears restoration/OCR output before stopping for invalid input or export loading, and clears each previous result before a retry. Regression checks covered identical reuploads and injected failures.

The initial default export pointed to the earlier run. Automatic discovery now selects the newest complete export, while older bundles remain on disk as experiment records.

Early crop assertions compared Streamlit JPEG previews with raw arrays and differed by 1 to 2 grayscale values. The tests were corrected to compare matching JPEG encodings. PNG download comparisons remain lossless.

The initial localhost test raised `PermissionError: [Errno 1] Operation not permitted` in the sandbox; the host rerun passed. Browser access returned `The browser access host is unavailable`, leaving browser interaction checks open.

Nonblocking warnings included an inaccessible pip cache, AppTest's missing `ScriptRunContext` and Streamlit's deprecated `use_container_width` image argument. The image argument was retained for the declared Streamlit ≥1.42 compatibility.

## Preserved files and cleanup

Verification did not retrain models or change architecture, weights, preprocessing or Phase 3 benchmark results. All 739 protected non-cache files matched their pre-test SHA-256 hashes, with none missing. See [preservation evidence](results/phase4_verification/preservation_evidence.json); the later automatic-export and CPU checks also recorded unchanged hashes.

Cleanup removed two `.DS_Store` files, seven bytecode files in generated `__pycache__` directories outside `.venv`, and an empty `figures/` directory in the incomplete run. Paths are recorded in [cleanup.json](results/phase4_verification/cleanup.json). The environment, notebooks, completed runs, canonical checkpoints, raw data, synthetic benchmark assets, manifests and incomplete run's `config.json` were retained.

## Manual browser checks still open

1. Check the three-column comparison, full-page viewer and crop controls at desktop and narrow viewport sizes. Verify whole-page fit and pointer/keyboard scrolling at 100% and 200%.
2. Upload with the native file picker and drag-and-drop. Server-side upload handling passed AppTest; browser gestures remain unchecked.
3. Download and open both restored PNGs and all three OCR text files through the browser. Payload bytes passed automated checks; saved files remain unchecked. Expected names are `baseline_restored.png`, `residual_restored.png` and `{original,baseline,residual}_ocr.txt`.
4. Exercise browser zoom, refresh and fresh-page loading. AppTest reruns cover session transitions but do not verify browser rendering.

## Launch and test commands

From Terminal on the local Mac:

```bash
cd /Users/andrew/Documents/Projects/GENAI_CAC
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501`. Select the exported validation example or upload an image, then click **Restore document**. Use **Extract text from all three versions** for OCR. Stop the server with Ctrl+C.

The HTTP smoke test used:

```bash
.venv/bin/python -m streamlit run app.py --server.headless true --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Reusable checks:

```bash
.venv/bin/python -m pip check
.venv/bin/python -m unittest discover -s tests -p 'test_phase4_runtime.py' -v
.venv/bin/python -m unittest discover -s tests -p 'test_phase4_app.py' -v
.venv/bin/python -m unittest discover -s tests -p 'test_phase4_*.py' -v
```

The runtime MPS diagnostic skips if the device is unavailable to the process. The current frontend suite has no MPS-dependent tests.
