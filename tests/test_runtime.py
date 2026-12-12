"""Exercise docrestore_runtime with the real exports, without training anything.

Covers the original two VAEs (results/<run>/export) and the winning VAE from
notebook 05 (results/final_v1/export_winner). Needs local files that are not in
Git: the sample pages in the export folders, data/raw, data/synthetic and Tesseract.
Run from the project root:
    .venv/bin/python -m unittest tests.test_runtime -v
"""
import csv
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

class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exports = runtime.discover_exports(ROOT)
        if not cls.exports:
            raise AssertionError("No complete exports of the original VAEs found")
        cls.loaded = {folder: runtime.load_models(folder, "cpu") for folder in cls.exports}
        cls.primary = cls.exports[0]
        cls.example_path = cls.primary / "reload_example.png"
        cls.example = runtime.decode_image(cls.example_path.read_bytes())
        cls.winner_folder = runtime.discover_winner(ROOT)[0]
        cls.winner = runtime.load_winner(cls.winner_folder, "cpu")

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

    def test_02_both_exports_load_exact_trained_weights(self):
        for folder, loaded in self.loaded.items():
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

    def test_03_validation_example_cpu_each_export(self):
        for folder, loaded in self.loaded.items():
            with self.subTest(export=folder.parent.name):
                source = folder / "reload_example.png"
                image = runtime.decode_image(source.read_bytes())
                images, timings = runtime.restore_all(image, loaded, "cpu")
                self.assert_restoration(image, images, timings)

    def test_04_all_unseen_competition_images_cpu(self):
        sources = sorted((ROOT / "data" / "raw" / "test").glob("*.png"))
        self.assertEqual(len(sources), 72)
        for index, source in enumerate(sources):
            with self.subTest(image=source.name):
                image = runtime.decode_image(source.read_bytes())
                images, timings = runtime.restore_all(image, self.loaded[self.primary], "cpu")
                self.assert_restoration(image, images, timings)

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

    def test_16_winner_loads_and_reproduces_notebook_output(self):
        item = self.winner
        ckpt = torch.load(self.winner_folder / "winner_vae.pt", map_location="cpu", weights_only=True)
        self.assertEqual(item["name"], "hires_lat8")
        self.assertFalse(ckpt["smoke_only"])
        self.assertFalse(item["model"].training)
        self.assertEqual(item["params"], ckpt["params"])
        for key, value in item["model"].state_dict().items():
            torch.testing.assert_close(value, ckpt["state"][key], rtol=0, atol=0)
        example = runtime.decode_image((self.winner_folder / "example.png").read_bytes())
        cfg = item["config"]
        out = item["restore"](example, item["model"], patch=cfg["patch_size"], stride=cfg["stride"],
                              batch=32, device="cpu")
        expected = np.load(self.winner_folder / "example_expected.npy")
        self.assertEqual(out.shape, example.shape)
        self.assertLess(float(np.abs(out - expected).max()), 1e-4)

    def test_17_winner_restores_alongside_original_models(self):
        loaded = {"best": self.winner, **self.loaded[self.primary]}
        images, timings = runtime.restore_all(self.example, loaded, "cpu")
        self.assertEqual(tuple(images), ("original", "best", "baseline", "residual"))
        for name in ("best", "baseline", "residual"):
            self.assertEqual(images[name].shape, self.example.shape)
            self.assertEqual(images[name].dtype, np.uint8)
            self.assertGreaterEqual(timings[name], 0)
        repeat, _ = runtime.restore_all(self.example, loaded, "cpu")
        np.testing.assert_array_equal(repeat["best"], images["best"])

    def test_18_winner_smoke_and_bad_config_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            shutil.copy2(self.winner_folder / "docrestore_winner.py", folder)
            ckpt = torch.load(self.winner_folder / "winner_vae.pt", weights_only=True)
            ckpt["smoke_only"] = True
            torch.save(ckpt, folder / "winner_vae.pt")
            self.assertEqual(runtime.discover_winner(folder), [])
            with self.assertRaisesRegex(ValueError, "smoke run"):
                runtime.load_winner(folder)
            ckpt["smoke_only"] = False
            ckpt["config"]["pixel_range"] = [0, 255]
            torch.save(ckpt, folder / "winner_vae.pt")
            with self.assertRaisesRegex(ValueError, "pixel format"):
                runtime.load_winner(folder)


if __name__ == "__main__":
    unittest.main(verbosity=2)
