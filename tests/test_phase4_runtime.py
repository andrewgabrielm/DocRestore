"""Exercise the existing exports without training or changing Phase 3 artifacts.

Run from the project root:
    .venv/bin/python -m unittest discover -s tests -p 'test_phase4_runtime.py' -v
"""
import csv
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import pytesseract
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import docrestore_runtime as runtime

EVIDENCE_DIR = ROOT / "results" / "phase4_verification"
EVIDENCE = {"environment": {}, "exports": {}, "restorations": [], "ocr": {}}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def record_outputs(source, folder, images, timings, save=False):
    row = {
        "source": str(source.relative_to(ROOT)),
        "export": str(folder.relative_to(ROOT)),
        "shape": list(images["original"].shape),
        "timings_seconds": timings,
        "output_sha256": {
            name: hashlib.sha256(image.tobytes()).hexdigest()
            for name, image in images.items()
        },
    }
    if save:
        dest = EVIDENCE_DIR / "restored" / (folder.parent.name + "_" + source.stem)
        dest.mkdir(parents=True, exist_ok=True)
        for name, image in images.items():
            (dest / (name + ".png")).write_bytes(runtime.png_bytes(image))
        row["saved_directory"] = str(dest.relative_to(ROOT))
    EVIDENCE["restorations"].append(row)


class Phase4RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exports = runtime.discover_exports(ROOT)
        if not cls.exports:
            raise AssertionError("No complete Phase 3 exports found")
        cls.loaded = {folder: runtime.load_models(folder, "cpu") for folder in cls.exports}
        cls.primary = cls.exports[0]
        cls.example_path = cls.primary / "reload_example.png"
        cls.example = runtime.decode_image(cls.example_path.read_bytes())

    def assert_restoration(self, image, images, timings):
        self.assertEqual(set(images), {"original", "baseline", "residual"})
        np.testing.assert_array_equal(images["original"], image)
        for name in runtime.NAMES:
            self.assertEqual(images[name].shape, image.shape)
            self.assertEqual(images[name].dtype, np.uint8)
            self.assertTrue(np.isfinite(images[name]).all())
            self.assertGreaterEqual(timings[name], 0)

    def test_01_environment(self):
        packages = ("torch", "numpy", "Pillow", "streamlit", "pytesseract",
                    "matplotlib", "pandas", "scikit-image", "jupyter", "ipykernel", "scipy")
        info = {
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "packages": {p: importlib.metadata.version(p) for p in packages},
            "tesseract_executable": shutil.which("tesseract"),
            "tesseract_version": str(pytesseract.get_tesseract_version()),
            "tesseract_languages": pytesseract.get_languages(),
            "mps_built": torch.backends.mps.is_built(),
            "mps_available": torch.backends.mps.is_available(),
            "cuda_available": torch.cuda.is_available(),
        }
        self.assertEqual(Path(sys.prefix).resolve(), (ROOT / ".venv").resolve())
        self.assertIn("eng", info["tesseract_languages"])
        self.assertTrue(info["tesseract_executable"])
        self.assertEqual((torch.tensor([2.0]) * 3).item(), 6.0)
        EVIDENCE["environment"] = info

    def test_02_both_exports_load_exact_trained_weights(self):
        for folder, loaded in self.loaded.items():
            EVIDENCE["exports"][str(folder.relative_to(ROOT))] = {}
            for name, item in loaded.items():
                with self.subTest(export=folder.parent.name, model=name):
                    ckpt_path = folder / (name + "_vae.pt")
                    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                    model = item["model"]
                    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                    self.assertEqual(trainable, 6361)
                    self.assertEqual(item["params"], 6361)
                    self.assertFalse(model.training)
                    self.assertEqual(next(model.parameters()).device.type, "cpu")
                    self.assertFalse(ckpt["smoke_only"])
                    self.assertEqual(ckpt["epoch"], 40)
                    self.assertEqual(ckpt["seed"], 42)
                    for key, value in model.state_dict().items():
                        torch.testing.assert_close(value, ckpt["model_state_dict"][key], rtol=0, atol=0)
                    EVIDENCE["exports"][str(folder.relative_to(ROOT))][name] = {
                        "parameters": item["params"], "trainable_parameters": trainable,
                        "epoch": item["epoch"], "seed": item["seed"],
                        "config": item["config"], "model_module": ckpt["model_module"],
                        "inference_module": ckpt["inference_module"],
                        "checkpoint_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
                    }

    def test_03_validation_example_cpu_each_export(self):
        for folder, loaded in self.loaded.items():
            with self.subTest(export=folder.parent.name):
                source = folder / "reload_example.png"
                image = runtime.decode_image(source.read_bytes())
                images, timings = runtime.restore_all(image, loaded, "cpu")
                self.assert_restoration(image, images, timings)
                record_outputs(source, folder, images, timings, save=True)

    def test_04_all_unseen_competition_images_cpu(self):
        sources = sorted((ROOT / "data" / "raw" / "test").glob("*.png"))
        self.assertEqual(len(sources), 72)
        for index, source in enumerate(sources):
            with self.subTest(image=source.name):
                image = runtime.decode_image(source.read_bytes())
                images, timings = runtime.restore_all(image, self.loaded[self.primary], "cpu")
                self.assert_restoration(image, images, timings)
                record_outputs(source, self.primary, images, timings, save=index < 3)

    def test_05_small_odd_images_and_repeatability(self):
        rng = np.random.default_rng(42)
        for shape in [(1, 1), (31, 53), (129, 197), (257, 321)]:
            with self.subTest(shape=shape):
                image = rng.integers(0, 256, size=shape, dtype=np.uint8)
                first, timings = runtime.restore_all(image, self.loaded[self.primary], "cpu")
                second, _ = runtime.restore_all(image, self.loaded[self.primary], "cpu")
                self.assert_restoration(image, first, timings)
                for name in runtime.NAMES:
                    np.testing.assert_array_equal(first[name], second[name])

    def test_06_exported_tile_stitch_identity(self):
        class Identity(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.placeholder = torch.nn.Parameter(torch.zeros(1))

            def forward(self, x):
                return (x,)

        rng = np.random.default_rng(7)
        for folder, loaded in self.loaded.items():
            restore = loaded["baseline"]["restore"]
            for shape in [(1, 1), (37, 91), (129, 197), (257, 321)]:
                with self.subTest(export=folder.parent.name, shape=shape):
                    image = rng.integers(0, 256, size=shape, dtype=np.uint8)
                    output = restore(image, Identity(), patch=128, stride=96, device="cpu")
                    self.assertEqual(output.shape, image.shape)
                    np.testing.assert_allclose(output, image.astype(np.float32) / 255, atol=1e-7, rtol=0)

    def test_07_decode_formats_transparency_orientation_first_frame(self):
        for fmt in ("PNG", "JPEG", "TIFF", "BMP"):
            with self.subTest(format=fmt):
                b = io.BytesIO()
                Image.new("RGB", (53, 31), "white").save(b, format=fmt)
                image = runtime.decode_image(b.getvalue())
                self.assertEqual(image.shape, (31, 53))
                self.assertEqual(image.dtype, np.uint8)
                self.assertTrue((image == 255).all())
        b = io.BytesIO()
        im = Image.new("RGBA", (2, 1), (0, 0, 0, 0))
        im.putpixel((1, 0), (0, 0, 0, 255))
        im.save(b, format="PNG")
        np.testing.assert_array_equal(runtime.decode_image(b.getvalue()), [[255, 0]])
        b = io.BytesIO()
        im = Image.new("RGB", (31, 53), "white")
        exif = Image.Exif()
        exif[274] = 6
        im.save(b, format="JPEG", exif=exif)
        self.assertEqual(runtime.decode_image(b.getvalue()).shape, (31, 53))
        b = io.BytesIO()
        Image.new("L", (3, 2), 255).save(b, format="TIFF", save_all=True,
                                      append_images=[Image.new("L", (3, 2), 0)])
        self.assertTrue((runtime.decode_image(b.getvalue()) == 255).all())

    def test_08_invalid_oversized_images_and_png_roundtrip(self):
        with self.assertRaises(Exception):
            runtime.decode_image(b"not an image")
        b = io.BytesIO()
        Image.new("L", (4001, 3000), 255).save(b, format="PNG")
        with self.assertRaisesRegex(ValueError, "12 megapixels"):
            runtime.decode_image(b.getvalue())
        np.testing.assert_array_equal(runtime.decode_image(runtime.png_bytes(self.example)), self.example)

    def test_09_ocr_all_versions_all_layouts(self):
        images, _ = runtime.restore_all(self.example, self.loaded[self.primary], "cpu")
        for psm in (6, 3, 11):
            with self.subTest(psm=psm):
                texts = runtime.run_ocr(images, psm)
                self.assertEqual(set(texts), set(images))
                self.assertTrue(all(isinstance(text, str) for text in texts.values()))
                self.assertTrue(texts["original"].strip())
                EVIDENCE["ocr"][str(psm)] = {key: {"characters": len(value), "text": value}
                                           for key, value in texts.items()}

    def test_10_invalid_export_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            with self.assertRaises(FileNotFoundError):
                runtime.load_models(folder)
            for filename in ("../model.py", "/tmp/model.py", "model.txt"):
                with self.subTest(filename=filename), self.assertRaises(ValueError):
                    runtime.import_export(folder, filename)
            self.assertEqual(runtime.discover_exports(folder), [])

    def test_11_smoke_and_incompatible_preprocessing_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in runtime.NAMES:
                shutil.copy2(self.primary / (name + "_vae.pt"), folder)
            for source in self.primary.glob("*.py"):
                shutil.copy2(source, folder)
            checkpoint = torch.load(folder / "baseline_vae.pt", weights_only=True)
            checkpoint["smoke_only"] = True
            torch.save(checkpoint, folder / "baseline_vae.pt")
            with self.assertRaisesRegex(ValueError, "smoke run"):
                runtime.load_models(folder)
            shutil.copy2(self.primary / "baseline_vae.pt", folder)
            checkpoint = torch.load(folder / "residual_vae.pt", weights_only=True)
            checkpoint["config"]["stride"] = 64
            torch.save(checkpoint, folder / "residual_vae.pt")
            with self.assertRaisesRegex(ValueError, "different preprocessing"):
                runtime.load_models(folder)

    def test_12_invalid_inference_output_rejected(self):
        for bad_output in (np.zeros((1, 1), np.float32),
                           np.full(self.example.shape, np.nan, np.float32)):
            copied = {key: dict(value) for key, value in self.loaded[self.primary].items()}
            copied["baseline"]["restore"] = lambda *args, **kwargs: bad_output
            with self.assertRaisesRegex(RuntimeError, "invalid restoration output"):
                runtime.restore_all(self.example, copied)

    @unittest.skipUnless(torch.backends.mps.is_available(), "Apple MPS unavailable in this process")
    def test_13_mps_models_and_inference(self):
        mps = runtime.load_models(self.primary, "mps")
        for item in mps.values():
            self.assertEqual(next(item["model"].parameters()).device.type, "mps")
        sources = [self.example_path] + sorted((ROOT / "data/raw/test").glob("*.png"))[:2]
        EVIDENCE["mps"] = []
        for source in sources:
            image = runtime.decode_image(source.read_bytes())
            cpu_images, _ = runtime.restore_all(image, self.loaded[self.primary], "cpu")
            mps_images, timings = runtime.restore_all(image, mps, "mps")
            self.assert_restoration(image, mps_images, timings)
            difference = {}
            for name in runtime.NAMES:
                max_diff = int(np.abs(cpu_images[name].astype(np.int16) -
                                     mps_images[name].astype(np.int16)).max())
                self.assertLessEqual(max_diff, 2)
                difference[name] = max_diff
            EVIDENCE["mps"].append({"source": str(source.relative_to(ROOT)),
                                    "timings_seconds": timings,
                                    "cpu_max_absolute_uint8_difference": difference})

    def test_14_saved_clean_heldout_and_blurred_noisy_pages(self):
        run = self.primary.parent
        splits = json.loads((run / "splits.json").read_text())["splits"]
        with (run / "pages.csv").open() as handle:
            page = next(row for row in csv.DictReader(handle)
                        if row["page_id"] in splits["test"])
        self.assertNotIn(page["page_id"], splits["train"])
        self.assertEqual(page["split"], "test")
        manifest = ROOT / "data" / "synthetic" / run.name / "manifest.csv"
        with manifest.open() as handle:
            synthetic = next(row for row in csv.DictReader(handle)
                             if row["variant"] == "moderate")
        self.assertGreater(float(synthetic["sigma"]), 0)
        self.assertGreater(float(synthetic["noise"]), 0)
        sources = [ROOT / page["clean"], Path(synthetic["degraded"])]
        for source in sources:
            with self.subTest(source=str(source.relative_to(ROOT))):
                image = runtime.decode_image(source.read_bytes())
                images, timings = runtime.restore_all(image, self.loaded[self.primary], "cpu")
                self.assert_restoration(image, images, timings)
                record_outputs(source, self.primary, images, timings)

    def test_15_runtime_matches_direct_exported_restoration(self):
        images, _ = runtime.restore_all(self.example, self.loaded[self.primary], "cpu")
        for name, item in self.loaded[self.primary].items():
            with self.subTest(model=name):
                cfg = item["config"]
                direct = item["restore"](self.example, item["model"],
                                         patch=cfg["patch_size"], stride=cfg["stride"],
                                         batch=32, device="cpu")
                self.assertEqual(direct.shape, self.example.shape)
                self.assertTrue(np.isfinite(direct).all())
                self.assertGreaterEqual(float(direct.min()), 0)
                self.assertLessEqual(float(direct.max()), 1)
                quantized = np.rint(np.clip(direct, 0, 1) * 255).astype(np.uint8)
                np.testing.assert_array_equal(images[name], quantized)

    def test_16_canonical_checkpoints_match_older_export_weights(self):
        older = ROOT / "results" / "phase3_20261125_225728_849556" / "export"
        self.assertIn(older, self.loaded)
        EVIDENCE["canonical_checkpoints"] = {}
        for name, item in self.loaded[older].items():
            with self.subTest(model=name):
                path = ROOT / "checkpoints" / (name + "_vae.pt")
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                self.assertFalse(checkpoint["smoke_only"])
                self.assertEqual(checkpoint["config"], item["config"])
                self.assertEqual(checkpoint["seed"], item["seed"])
                self.assertEqual(checkpoint["epoch"], item["epoch"])
                state = item["model"].state_dict()
                self.assertEqual(set(checkpoint["model_state_dict"]), set(state))
                for key, value in state.items():
                    torch.testing.assert_close(value, checkpoint["model_state_dict"][key],
                                               rtol=0, atol=0)
                EVIDENCE["canonical_checkpoints"][name] = {
                    "path": str(path.relative_to(ROOT)),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "matches_loaded_export": str(older.relative_to(ROOT)),
                }


def tearDownModule():
    write_json(EVIDENCE_DIR / "runtime_evidence.json", EVIDENCE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
