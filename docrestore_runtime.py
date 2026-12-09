"""Phase 4 inference helpers. Use only your own trusted Phase 3 exports."""
from pathlib import Path
import importlib.util
import hashlib
import io
import time

import numpy as np
import torch
from PIL import Image, ImageOps

NAMES = ('baseline', 'residual')
MAX_PIXELS = 12_000_000


def discover_exports(root):
    """Find complete run-specific export folders (newest first)."""
    return sorted((p for p in (Path(root) / 'results').glob('*/export')
                   if all((p / f'{name}_vae.pt').is_file() for name in NAMES)),
                  reverse=True)


def import_export(folder, filename):
    # Module filenames come from the trusted checkpoint metadata. Restrict to this folder.
    if not isinstance(filename, str) or Path(filename).name != filename or not filename.endswith('.py'):
        raise ValueError('Invalid exported module filename')
    path = (folder / filename).resolve()
    if path.parent != folder or not path.is_file():
        raise FileNotFoundError(f'Missing exported module: {filename}')
    key = 'docrestore_export_' + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(key, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_models(folder, device='cpu'):
    """Load the exact model and inference modules recorded in each checkpoint."""
    folder = Path(folder).resolve()
    loaded = {}
    for name in NAMES:
        ckpt = torch.load(folder / f'{name}_vae.pt', map_location='cpu', weights_only=True)
        if ckpt.get('format_version') != 1 or ckpt.get('smoke_only', True):
            raise ValueError(f'{name}: expected a full Phase 3 version-1 checkpoint, not a smoke run')
        cfg = ckpt['config']
        if cfg['residual'] != (name == 'residual'):
            raise ValueError(f'{name}: incorrect architecture flag')
        patch, stride = cfg['patch_size'], cfg['stride']
        if not isinstance(patch, int) or not isinstance(stride, int) or patch <= 0 or patch % 4 or not 0 < stride <= patch:
            raise ValueError(f'{name}: invalid patch configuration')
        if cfg.get('pixel_range') != [0, 1] or cfg.get('in_channels') != 1:
            raise ValueError(f'{name}: incompatible pixel format')
        cls = import_export(folder, ckpt['model_module']).VAE
        restore = import_export(folder, ckpt['inference_module']).restore_document
        model = cls(residual=cfg['residual'])
        model.load_state_dict(ckpt['model_state_dict'], strict=True)
        model.to(device).eval()
        loaded[name] = dict(model=model, restore=restore, config=cfg,
                            seed=ckpt['seed'], epoch=ckpt['epoch'],
                            params=sum(p.numel() for p in model.parameters()))
    if any(loaded['baseline']['config'][k] != loaded['residual']['config'][k]
           for k in ('patch_size', 'stride', 'pixel_range', 'in_channels')):
        raise ValueError('The two checkpoints have different preprocessing configurations')
    return loaded


def discover_winner(root):
    """Find notebook 05 winner exports (results/<run>/export_winner), newest first."""
    return sorted((p for p in (Path(root) / 'results').glob('*/export_winner')
                   if (p / 'winner_vae.pt').is_file() and (p / 'docrestore_winner.py').is_file()),
                  key=lambda p: (p / 'winner_vae.pt').stat().st_mtime, reverse=True)


def load_winner(folder, device='cpu'):
    """Load the winning VAE exported by notebook 05 (format version 2)."""
    folder = Path(folder).resolve()
    ckpt = torch.load(folder / 'winner_vae.pt', map_location='cpu', weights_only=True)
    if ckpt.get('format_version') != 2 or ckpt.get('smoke_only', True):
        raise ValueError('winner: expected a full notebook 05 version-2 checkpoint, not a smoke run')
    cfg = ckpt['config']
    patch, stride = cfg['patch_size'], cfg['stride']
    if not isinstance(patch, int) or not isinstance(stride, int) or patch <= 0 or patch % 4 or not 0 < stride <= patch:
        raise ValueError('winner: invalid patch configuration')
    if cfg.get('pixel_range') != [0, 1] or cfg.get('in_channels') != 1:
        raise ValueError('winner: incompatible pixel format')
    module = import_export(folder, ckpt['model_module'])
    model = module.BUILDERS[ckpt['builder']]()
    model.load_state_dict(ckpt['state'], strict=True)
    model.to(device).eval()
    return dict(model=model, restore=module.restore_document, config=cfg,
                seed=ckpt['seed'], epoch=ckpt['best_epoch'], name=ckpt['name'],
                family=ckpt['family'], val_gradient_mae=ckpt['val_gradient_mae'],
                params=sum(p.numel() for p in model.parameters()))


def decode_image(raw):
    """Respect EXIF orientation, composite transparency on white, keep native resolution."""
    with Image.open(io.BytesIO(raw)) as source:
        if source.width * source.height > MAX_PIXELS:
            raise ValueError('Image exceeds 12 megapixels. Crop or resize it before uploading.')
        im = ImageOps.exif_transpose(source)
        rgba = im.convert('RGBA')
        white = Image.new('RGBA', rgba.size, 'white')
        gray = Image.alpha_composite(white, rgba).convert('L')
        return np.asarray(gray, dtype=np.uint8).copy()


def synchronize(device):
    if str(device) == 'mps':
        torch.mps.synchronize()


def restore_all(image, loaded, device='cpu'):
    """Restore with every loaded model using its exported patch inference function."""
    images = {'original': image}
    timings = {}
    for name, item in loaded.items():
        cfg = item['config']
        synchronize(device)
        start = time.perf_counter()
        out = item['restore'](image, item['model'], patch=cfg['patch_size'],
                              stride=cfg['stride'], batch=32, device=device)
        synchronize(device)
        timings[name] = time.perf_counter() - start
        if out.shape != image.shape or not np.isfinite(out).all():
            raise RuntimeError(f'{name}: invalid restoration output')
        images[name] = np.rint(np.clip(out, 0, 1) * 255).astype(np.uint8)
    return images, timings


def png_bytes(image):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format='PNG')
    return buffer.getvalue()


def run_ocr(images, psm=6):
    import pytesseract
    # Same OCR settings for all three images; no ground truth assumed.
    return {key: pytesseract.image_to_string(Image.fromarray(value), lang='eng',
                                            config=f'--psm {int(psm)}', timeout=60).strip()
            for key, value in images.items()}
