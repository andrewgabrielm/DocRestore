"""Exercise the Streamlit app with the real exports on CPU: the winning VAE
(results/final_v1/export_winner) plus the two original VAEs (results/<run>/export).

Needs local files that are not in Git: the sample pages in the export folders,
data/raw/test and Tesseract.
Run: .venv/bin/python -m unittest tests.test_app -v
AppTest checks server-side widgets and download bytes; browser layout and the
operating system's upload/download dialogs still need a browser check.
"""
import base64
import shutil
import tempfile
from html.parser import HTMLParser
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from streamlit.testing.v1 import AppTest
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage

from docrestore_runtime import discover_exports, discover_winner, restore_all


ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ('original', 'best', 'baseline', 'residual')   # display order in the app
MODELS = VERSIONS[1:]


class AppTests(unittest.TestCase):
    def setUp(self):
        self.storage = None

        def capture_storage(*args, **kwargs):
            self.storage = MemoryMediaFileStorage(*args, **kwargs)
            return self.storage

        self.media_patch = patch(
            'streamlit.testing.v1.app_test.MemoryMediaFileStorage',
            side_effect=capture_storage,
        )
        self.media_patch.start()
        self.addCleanup(self.media_patch.stop)
        self.app = AppTest.from_file(ROOT / 'app.py', default_timeout=60).run()
        self.assertHealthy()

    def assertHealthy(self):
        self.assertEqual(len(self.app.exception), 0,
                         [e.message for e in self.app.exception])

    def widget(self, kind, label):
        return next(w for w in getattr(self.app, kind) if w.label == label)

    def sample(self):
        self.widget('checkbox', 'Use the exported validation example instead').check().run()
        self.assertHealthy()

    def restore(self):
        self.widget('button', 'Restore document').click().run()
        self.assertHealthy()
        self.assertEqual(len(self.app.error), 0, [e.value for e in self.app.error])
        self.assertIn('restoration', self.app.session_state)

    def extract(self):
        self.widget('button', 'Extract text from all versions').click().run()
        self.assertHealthy()
        self.assertEqual(len(self.app.error), 0, [e.value for e in self.app.error])
        self.assertIn('ocr_result', self.app.session_state)

    def upload(self, filename, content):
        self.app.file_uploader[0].set_value((filename, content, 'image/png')).run()
        self.assertHealthy()

    def media(self, url):
        return self.storage.get_file(url.rsplit('/', 1)[-1]).content

    def assertOutputsCleared(self):
        for key in ('input_key', 'restoration', 'ocr_result'):
            self.assertNotIn(key, self.app.session_state)

    def assertFullDocument(self, expected, mode):
        class ImageParser(HTMLParser):
            def __init__(self):
                super().__init__()
                self.images = []

            def handle_starttag(self, tag, attrs):
                if tag == 'img':
                    self.images.append(dict(attrs))

        viewers = self.app.get('html')
        self.assertEqual(len(viewers), 1)
        body = viewers[0].proto.body
        self.assertIn('overflow:auto', body.replace(' ', ''))
        self.assertIn('tabindex="0"', body)
        parser = ImageParser()
        parser.feed(body)
        self.assertEqual(len(parser.images), 1)
        image = parser.images[0]
        self.assertTrue(image['src'].startswith('data:image/png;base64,'))
        payload = base64.b64decode(image['src'].split(',', 1)[1], validate=True)
        with Image.open(io.BytesIO(payload)) as im:
            self.assertEqual(im.format, 'PNG')
            self.assertEqual(im.size, (expected.shape[1], expected.shape[0]))
            np.testing.assert_array_equal(np.asarray(im), expected)
        styles = dict(part.strip().split(':', 1)
                      for part in image['style'].split(';') if ':' in part)
        styles = {key.strip(): value.strip() for key, value in styles.items()}
        if mode == 'Fit whole page':
            self.assertEqual(styles['max-width'], '100%')
            self.assertEqual(styles['width'], 'auto')
        else:
            scale = 1 if mode == '100%' else 2
            self.assertEqual(styles['width'], f'{expected.shape[1] * scale}px')
            self.assertEqual(styles['max-width'], 'none')

    def test_plain_language_guidance_visible_before_upload(self):
        headings = [element.value for element in self.app.subheader]
        self.assertIn('How to use DocRestore', headings)
        text = '\n'.join(element.value for element in self.app.markdown).lower()
        for term in ('upload', 'restore document', 'full document', 'ocr',
                     'best vae', 'baseline', 'residual'):
            self.assertIn(term, text)
        self.assertEqual(len(self.app.get('html')), 0)

    def test_full_document_versions_and_zoom_keep_restoration_and_ocr(self):
        self.sample()
        self.restore()
        self.extract()
        images, timings = self.app.session_state['restoration']
        original_ocr = self.app.session_state['ocr_result']
        self.assertEqual(self.widget('selectbox', 'Document to view').value, 'best')
        self.assertEqual(self.widget('radio', 'View size').value, 'Fit whole page')
        for name in VERSIONS:
            self.widget('selectbox', 'Document to view').select(name).run()
            for mode in ('Fit whole page', '100%', '200%'):
                with self.subTest(version=name, mode=mode):
                    self.widget('radio', 'View size').set_value(mode).run()
                    self.assertHealthy()
                    self.assertFullDocument(images[name], mode)
                    current_images, current_timings = self.app.session_state['restoration']
                    self.assertEqual(current_timings, timings)
                    for key in images:
                        np.testing.assert_array_equal(current_images[key], images[key])
                    self.assertEqual(self.app.session_state['ocr_result'], original_ocr)

    def test_full_document_wide_upload_retains_entire_native_image(self):
        page = np.full((129, 1601), 255, dtype=np.uint8)
        page[:, :13] = 0
        page[::2, -17:] = 0
        raw = io.BytesIO()
        Image.fromarray(page).save(raw, format='PNG')
        self.upload('wide-document.png', raw.getvalue())
        self.restore()
        images, _ = self.app.session_state['restoration']
        np.testing.assert_array_equal(images['original'], page)
        for name in VERSIONS:
            self.widget('selectbox', 'Document to view').select(name).run()
            for mode in ('Fit whole page', '100%', '200%'):
                with self.subTest(version=name, mode=mode):
                    self.widget('radio', 'View size').set_value(mode).run()
                    self.assertHealthy()
                    self.assertFullDocument(images[name], mode)

    def test_startup_uses_latest_complete_final_export(self):
        exports = discover_exports(ROOT)
        self.assertGreaterEqual(len(exports), 1)
        self.assertNotIn('Phase 3 run', [w.label for w in self.app.selectbox])
        self.assertNotIn('Specify a local export folder', [w.label for w in self.app.checkbox])
        self.assertNotIn('Export folder', [w.label for w in self.app.text_input])
        self.assertNotIn('Inference device', [w.label for w in self.app.selectbox])
        self.assertEqual(len(self.app.sidebar.success), 1)
        self.assertIn('3 models loaded, including the winning VAE', self.app.sidebar.success[0].value)
        self.assertEqual(len(self.app.download_button), 0)
        self.assertEqual(len(self.app.info), 1)
        self.sample()
        self.assertEqual(self.app.session_state['input_key'][1], str(exports[0]))
        self.assertEqual(self.app.session_state['input_key'][2], str(discover_winner(ROOT)[0]))

    def test_validation_restoration_and_png_download_payloads(self):
        self.sample()
        self.restore()
        images, timings = self.app.session_state['restoration']
        self.assertEqual(tuple(images), VERSIONS)
        self.assertEqual(len(self.app.image), 2 * len(VERSIONS))   # comparison row + zoom row
        self.assertEqual(len(self.app.download_button), len(MODELS))
        for name in MODELS:
            self.assertGreater(timings[name], 0)
            download = self.app.download_button(key=f'png_{name}')
            with Image.open(io.BytesIO(self.media(download.proto.url))) as im:
                self.assertEqual(im.format, 'PNG')
                np.testing.assert_array_equal(np.asarray(im), images[name])
            download.click().run()
            self.assertHealthy()
            self.assertIn('restoration', self.app.session_state)

    def test_zoom_sliders_use_same_region_for_every_image(self):
        self.sample()
        self.restore()
        self.widget('slider', 'Horizontal crop position (%)').set_value(100).run()
        self.widget('slider', 'Vertical crop position (%)').set_value(0).run()
        self.assertHealthy()
        images, _ = self.app.session_state['restoration']
        h, w = images['original'].shape
        cw, ch = min(320, w), min(200, h)
        for element, name in zip(self.app.image[-len(VERSIONS):], images):
            with Image.open(io.BytesIO(self.media(element.value[0]))) as im:
                # Apply the installed Streamlit preview's quality-100 JPEG
                # encoding to the expected region before exact comparison.
                self.assertEqual(im.format, 'JPEG')
                expected_bytes = io.BytesIO()
                Image.fromarray(images[name][:ch, w-cw:w]).save(
                    expected_bytes, format='JPEG', quality=100)
                with Image.open(io.BytesIO(expected_bytes.getvalue())) as expected:
                    np.testing.assert_array_equal(np.asarray(im), np.asarray(expected))

    def test_real_ocr_tabs_text_downloads_and_layout_change(self):
        self.sample()
        self.restore()
        self.extract()
        psm, texts = self.app.session_state['ocr_result']
        self.assertEqual(psm, 6)
        self.assertEqual(tuple(texts), VERSIONS)
        self.assertTrue(any(texts.values()), 'Real validation OCR should return some text')
        self.assertEqual(len(self.app.tabs), len(VERSIONS))
        for name, text in texts.items():
            download = self.app.download_button(key=f'txt_{name}')
            self.assertEqual(self.media(download.proto.url).decode('utf-8'), text)
        self.app.download_button(key='txt_original').click().run()
        self.assertHealthy()
        for psm in (3, 11):
            self.widget('selectbox', 'Page layout').select(psm).run()
            self.assertEqual(len(self.app.tabs), 0)   # no OCR text shown
            self.assertTrue(any('Extract text again' in e.value for e in self.app.info))
            self.extract()
            self.assertEqual(self.app.session_state['ocr_result'][0], psm)

    def test_cpu_only_restoration_even_when_mps_is_available(self):
        with patch.object(torch.backends.mps, 'is_available', return_value=True), \
                patch('docrestore_runtime.restore_all', wraps=restore_all) as restore_spy:
            self.app.run()
            self.assertHealthy()
            self.assertNotIn('Inference device', [w.label for w in self.app.selectbox])
            self.sample()
            self.assertEqual(self.app.session_state['input_key'][3], 'cpu')
            self.restore()
            restore_spy.assert_called_once()
            image, loaded, device = restore_spy.call_args.args
            self.assertEqual(device, 'cpu')
            self.assertEqual(image.shape,
                             self.app.session_state['restoration'][0]['original'].shape)
            for item in loaded.values():
                self.assertEqual({p.device.type for p in item['model'].parameters()}, {'cpu'})

    def test_unseen_upload_and_changed_image_clear_previous_results(self):
        pages = sorted((ROOT / 'data/raw/test').glob('*.png'))
        self.assertGreaterEqual(len(pages), 2)
        self.upload(pages[0].name, pages[0].read_bytes())
        self.restore()
        with Image.open(pages[0]) as im:
            self.assertEqual(self.app.session_state['restoration'][0]['original'].shape,
                             (im.height, im.width))
        self.upload(pages[1].name, pages[1].read_bytes())
        self.assertNotIn('restoration', self.app.session_state)
        self.assertNotIn('ocr_result', self.app.session_state)
        self.assertEqual(len(self.app.download_button), 0)
        self.restore()

    def test_removing_upload_clears_results_before_same_file_reupload(self):
        page = sorted((ROOT / 'data/raw/test').glob('*.png'))[0]
        self.upload(page.name, page.read_bytes())
        self.restore()
        self.extract()
        self.app.file_uploader[0].clear().run()
        self.assertHealthy()
        self.assertOutputsCleared()
        self.upload(page.name, page.read_bytes())
        self.assertNotIn('restoration', self.app.session_state)
        self.assertEqual(len(self.app.download_button), 0)

    def test_invalid_image_has_friendly_error_and_clears_results(self):
        page = sorted((ROOT / 'data/raw/test').glob('*.png'))[0]
        self.upload(page.name, page.read_bytes())
        self.restore()
        self.upload('invalid.png', b'not an image')
        self.assertEqual(len(self.app.error), 1)
        self.assertTrue(self.app.error[0].value.startswith('Cannot read image:'))
        self.assertOutputsCleared()
        self.upload(page.name, page.read_bytes())
        self.assertNotIn('restoration', self.app.session_state)

    def test_small_transparent_upload_restores_without_crop_sliders(self):
        im = Image.new('RGBA', (19, 13), (0, 0, 0, 0))
        im.putpixel((3, 4), (0, 0, 0, 255))
        raw = io.BytesIO()
        im.save(raw, format='PNG')
        self.upload('transparent.png', raw.getvalue())
        self.restore()
        images, _ = self.app.session_state['restoration']
        self.assertEqual(len(self.app.slider), 0)
        for arr in images.values():
            self.assertEqual(arr.shape, (13, 19))
        self.assertEqual(images['original'][0, 0], 255)
        self.assertEqual(images['original'][4, 3], 0)
        self.assertFullDocument(images['best'], 'Fit whole page')

    def test_automatic_export_change_clears_previous_results(self):
        self.sample()
        self.restore()
        # Simulate discovery returning a different newest complete bundle (a copy).
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp).resolve() / 'export'
            shutil.copytree(discover_exports(ROOT)[0], other, ignore=shutil.ignore_patterns('__pycache__'))
            with patch('docrestore_runtime.discover_exports', return_value=[other]):
                self.app.run()
                self.assertHealthy()
                self.assertNotIn('restoration', self.app.session_state)
                self.assertNotIn('ocr_result', self.app.session_state)
                self.assertEqual(self.app.session_state['input_key'][1], str(other))
                self.restore()
                self.assertEqual(len(self.app.sidebar.success), 1)

    def test_missing_winner_falls_back_to_original_models(self):
        with patch('docrestore_runtime.discover_winner', return_value=[]):
            self.app.run()
            self.assertHealthy()
            self.assertEqual(len(self.app.sidebar.warning), 1)
            self.sample()
            self.restore()
            images, _ = self.app.session_state['restoration']
            self.assertEqual(tuple(images), ('original', 'baseline', 'residual'))
            self.assertEqual(self.widget('selectbox', 'Document to view').value, 'residual')

    def test_missing_and_incomplete_automatic_exports_clear_results(self):
        self.sample()
        self.restore()
        with patch('docrestore_runtime.discover_exports', return_value=[]):
            self.app.run()
            self.assertHealthy()
            self.assertEqual(len(self.app.warning), 1)
            self.assertOutputsCleared()
        # Exercise a discovered but subsequently incomplete bundle without
        # changing or deleting any real export artifacts.
        with patch('docrestore_runtime.discover_exports', return_value=[ROOT / 'tests']):
            self.app.run()
            self.assertHealthy()
            self.assertEqual(len(self.app.error), 1)
            self.assertTrue(self.app.error[0].value.startswith('Unable to load the model exports:'))
            self.assertOutputsCleared()

    def test_restoration_error_clears_previous_success(self):
        self.sample()
        self.restore()
        self.extract()
        with patch('docrestore_runtime.restore_all', side_effect=RuntimeError('test inference failure')):
            self.widget('button', 'Restore document').click().run()
        self.assertHealthy()
        self.assertTrue(any('test inference failure' in e.value for e in self.app.error))
        self.assertNotIn('restoration', self.app.session_state)
        self.assertNotIn('ocr_result', self.app.session_state)
        self.assertEqual(len(self.app.download_button), 0)

    def test_ocr_error_clears_previous_text_and_keeps_restoration(self):
        self.sample()
        self.restore()
        self.extract()
        with patch('docrestore_runtime.run_ocr', side_effect=RuntimeError('test OCR failure')):
            self.widget('button', 'Extract text from all versions').click().run()
        self.assertHealthy()
        self.assertTrue(any('test OCR failure' in e.value for e in self.app.error))
        self.assertNotIn('ocr_result', self.app.session_state)
        self.assertIn('restoration', self.app.session_state)
        self.assertEqual(len(self.app.tabs), 0)   # no OCR text shown
        self.assertEqual(len(self.app.download_button), len(MODELS))


if __name__ == '__main__':
    unittest.main()
