"""Architecture ablation for DocRestore: models, data, training and evaluation.

Data sampling, degradation, metrics, tiling and the MSE + beta*KL objective reproduce
notebooks/01_docrestore_final.ipynb, so the two original VAEs act as exact controls.
The Kaggle test split is never loaded here.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import math
import random
import re
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter, median_filter
from skimage.metrics import structural_similarity
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
DATA_SEED = 42
PATCH, STRIDE, BATCH, PATCHES_PER_PAGE = 128, 96, 32, 24
LR, BETA, VAL_EVERY = 0.002, 0.001, 5
RANGES = {'mild': (.5, 1., .01, .02), 'moderate': (1., 1.75, .02, .035), 'severe': (1.75, 2.5, .035, .05)}
VARIANTS = ['original', 'mild', 'moderate', 'severe']
DEVICE = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def rng_for(*keys):
    digest = hashlib.sha256('|'.join(map(str, keys)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], 'little'))


# ---------------------------------------------------------------- models

class VAE(nn.Module):
    """Original DocRestore VAE (control); residual=True gives the residual control."""
    def __init__(self, residual=False):
        super().__init__()
        self.residual = residual
        self.enc = nn.Sequential(nn.Conv2d(1, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU())
        self.mu, self.logvar = nn.Conv2d(32, 4, 1), nn.Conv2d(32, 4, 1)
        self.dec = nn.Sequential(nn.ConvTranspose2d(4, 16, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(16, 1, 4, 2, 1))

    def encode(self, y):
        h = self.enc(y)
        return self.mu(h), self.logvar(h).clamp(-10, 10)

    def decode(self, z, y):
        r = self.dec(z)
        return (y + torch.tanh(r)).clamp(0, 1) if self.residual else torch.sigmoid(r)

    def forward(self, y):
        mu, lv = self.encode(y)
        z = mu + torch.exp(.5 * lv) * torch.randn_like(mu) if self.training else mu
        return self.decode(z, y), mu, lv


class PlainCNN(nn.Module):
    """Deterministic full-resolution dilated residual CNN (non-generative control)."""
    def __init__(self, ch=16):
        super().__init__()
        layers = [nn.Conv2d(1, ch, 3, padding=1), nn.ReLU()]
        for d in (2, 4):
            layers += [nn.Conv2d(ch, ch, 3, padding=d, dilation=d), nn.ReLU()]
        self.net = nn.Sequential(*layers, nn.Conv2d(ch, 1, 3, padding=1))

    def forward(self, y):
        return (y + torch.tanh(self.net(y))).clamp(0, 1), None, None


def upsampler(cin, cout, resize):
    if resize:
        return nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'), nn.Conv2d(cin, cout, 3, padding=1))
    return nn.ConvTranspose2d(cin, cout, 4, 2, 1)


class DetailVAE(nn.Module):
    """Residual VAE plus a full-resolution dilated branch; options add one change each.

    skip: 64x64 encoder feature joins the decoder. latent: latent channels.
    resize: nearest upsample + conv replaces transposed conv. gate: learned [0,1] mask
    multiplies the correction. enc/dec/branch set channel widths.
    """
    def __init__(self, enc=(16, 32), dec=(16, 8), branch=16, latent=4, skip=False, resize=False, gate=False):
        super().__init__()
        self.skip, self.gate = skip, gate
        self.enc1, self.enc2 = nn.Conv2d(1, enc[0], 3, 2, 1), nn.Conv2d(enc[0], enc[1], 3, 2, 1)
        self.mu, self.logvar = nn.Conv2d(enc[1], latent, 1), nn.Conv2d(enc[1], latent, 1)
        self.up1 = upsampler(latent, dec[0], resize)
        self.up2 = upsampler(dec[0] + (enc[0] if skip else 0), dec[1], resize)
        layers = [nn.Conv2d(1, branch, 3, padding=1), nn.ReLU()]
        for d in (2, 4):
            layers += [nn.Conv2d(branch, branch, 3, padding=d, dilation=d), nn.ReLU()]
        self.branch = nn.Sequential(*layers)
        self.out = nn.Conv2d(dec[1] + branch, 2 if gate else 1, 3, padding=1)

    def encode(self, y):
        h = F.relu(self.enc2(F.relu(self.enc1(y))))
        return self.mu(h), self.logvar(h).clamp(-10, 10)

    def decode(self, z, y):
        u = F.relu(self.up1(z))
        if self.skip:
            u = torch.cat([u, F.relu(self.enc1(y))], 1)
        o = self.out(torch.cat([F.relu(self.up2(u)), self.branch(y)], 1))
        r = torch.tanh(o[:, :1])
        if self.gate:
            r = r * torch.sigmoid(o[:, 1:])
        return (y + r).clamp(0, 1)

    def forward(self, y):
        mu, lv = self.encode(y)
        z = mu + torch.exp(.5 * lv) * torch.randn_like(mu) if self.training else mu
        return self.decode(z, y), mu, lv


# Each detail variant changes one thing relative to 'detail'.
MODELS = {
    'baseline':     (lambda: VAE(False), 'Control: original baseline VAE'),
    'residual':     (lambda: VAE(True), 'Control: original residual VAE'),
    'cnn':          (lambda: PlainCNN(), 'Control: full-resolution residual CNN, no VAE'),
    'detail':       (lambda: DetailVAE(), 'Residual VAE + full-resolution branch'),
    'detail_small': (lambda: DetailVAE(enc=(8, 16), dec=(8, 8), branch=13), 'detail, size-matched to 6,361 parameters'),
    'detail_skip':  (lambda: DetailVAE(skip=True), 'detail + 64x64 skip'),
    'detail_lat8':  (lambda: DetailVAE(latent=8), 'detail + 8 latent channels'),
    'detail_resize': (lambda: DetailVAE(resize=True), 'detail + upsample-convolution decoder'),
    'detail_gate':  (lambda: DetailVAE(gate=True), 'detail + gated correction'),
}
VAE_CANDIDATES = [n for n in MODELS if n.startswith('detail')]


def count_params(m):
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------- data

def read_gray(path):
    with Image.open(path) as im:
        return np.array(im.convert('L'), dtype=np.uint8)


def load_pages():
    """Train and validation pages only; the test split is deliberately not read."""
    splits = json.loads((ROOT / 'data/splits.json').read_text())['splits']
    raw = ROOT / 'data/raw'
    pages = {p: (read_gray(raw / 'train' / f'{p}.png'), read_gray(raw / 'train_cleaned' / f'{p}.png'))
             for p in splits['train'] + splits['val']}
    return pages, {'train': splits['train'], 'val': splits['val']}


def degrade(clean, sigma, noise, rng):
    image = Image.fromarray(clean)
    if sigma > 0: image = image.filter(ImageFilter.GaussianBlur(float(sigma)))
    a = np.asarray(image, dtype=np.float32) / 255
    if noise > 0: a += rng.normal(0, noise, a.shape).astype(np.float32)
    return np.rint(np.clip(a, 0, 1) * 255).astype(np.uint8)


def fixed_variant(pid, variant, clean):
    rng = rng_for(DATA_SEED, 'fixed', pid, variant)
    a, b, c, d = RANGES[variant]
    sigma, noise = float(rng.uniform(a, b)), float(rng.uniform(c, d))
    return degrade(clean, sigma, noise, rng), sigma, noise


def pad_page(a):
    h, w = a.shape
    ph = PATCH + math.ceil(max(0, h - PATCH) / STRIDE) * STRIDE
    pw = PATCH + math.ceil(max(0, w - PATCH) / STRIDE) * STRIDE
    return np.pad(a, ((0, ph - h), (0, pw - w)), constant_values=255)


def positions(shape):
    return [(i, j) for i in range(0, shape[0] - PATCH + 1, STRIDE) for j in range(0, shape[1] - PATCH + 1, STRIDE)]


def tile(a):
    padded = pad_page(a); pos = positions(padded.shape)
    return np.stack([padded[i:i + PATCH, j:j + PATCH] for i, j in pos]), pos, padded.shape


def epoch_data(pages, train_ids, seed, epoch):
    yy, xx = [], []
    for pid in train_ids:
        r = rng_for(DATA_SEED, seed, epoch, pid); original, clean = pages[pid]
        severity = r.choice(list(RANGES)); a, b, c, d = RANGES[severity]
        sigma = float(r.uniform(a, b)); noise = float(r.uniform(c, d)); kind = r.choice(['both', 'blur', 'noise'], p=[.6, .2, .2])
        synth = degrade(clean, sigma if kind != 'noise' else 0, noise if kind != 'blur' else 0, r)
        pc, po, ps = pad_page(clean), pad_page(original), pad_page(synth)
        pos = positions(pc.shape); text = [k for k, (i, j) in enumerate(pos) if (pc[i:i + PATCH, j:j + PATCH] < 128).mean() > .01]
        for _ in range(PATCHES_PER_PAGE):
            k = int(r.choice(text)) if text and r.random() < .8 else int(r.integers(len(pos)))
            i, j = pos[k]; source = [po, ps, pc][int(r.choice(3, p=[.5, .45, .05]))]
            yy.append(source[i:i + PATCH, j:j + PATCH]); xx.append(pc[i:i + PATCH, j:j + PATCH])
    ds = TensorDataset(torch.from_numpy(np.stack(yy))[:, None], torch.from_numpy(np.stack(xx))[:, None])
    return DataLoader(ds, batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(seed * 10000 + epoch))


def val_inputs(pages, val_ids):
    return {(p, v): (pages[p][0] if v == 'original' else fixed_variant(p, v, pages[p][1])[0]) for p in val_ids for v in VARIANTS}


# ---------------------------------------------------------------- inference and metrics

@torch.inference_mode()
def restore(image, model, device=None):
    device = device or next(model.parameters()).device
    patches, pos, shape = tile(image)
    total = np.zeros(shape, np.float32); count = np.zeros_like(total)
    model.eval()
    for s in range(0, len(pos), BATCH):
        out = model(torch.from_numpy(patches[s:s + BATCH])[:, None].to(device, dtype=torch.float32) / 255)[0][:, 0].cpu().numpy()
        for p, (i, j) in zip(out, pos[s:s + BATCH]):
            total[i:i + PATCH, j:j + PATCH] += p; count[i:i + PATCH, j:j + PATCH] += 1
    h, w = image.shape
    return (total / count)[:h, :w]


def median_background(y):
    """Classical reference: keep pixels darker than the local median background."""
    a = y / 255.; b = median_filter(a, size=23)
    return np.where(a < b - .1, a, 1.0).astype(np.float32)


def unsharp(y):
    return np.asarray(Image.fromarray(y).filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3)), np.float32) / 255


def grad_mae(a, b):
    return float((np.abs(np.diff(a, axis=0) - np.diff(b, axis=0)).mean() + np.abs(np.diff(a, axis=1) - np.diff(b, axis=1)).mean()) / 2)


def image_metrics(pred, clean):
    p = np.asarray(pred, np.float32); x = np.asarray(clean, np.float32); err = np.abs(p - x); mse = float((err ** 2).mean())
    fg, pp = x < .5, p < .5
    tp, fp, fn = int((pp & fg).sum()), int((pp & ~fg).sum()), int((~pp & fg).sum())
    return dict(mse=mse, psnr=float(-10 * np.log10(max(mse, 1e-12))), ssim=float(structural_similarity(x, p, data_range=1)),
                gradient_mae=grad_mae(p, x), text_f1=2 * tp / max(2 * tp + fp + fn, 1))


def evaluate(fn, inputs, pages):
    return pd.DataFrame([dict(page_id=p, variant=v, **image_metrics(fn(y), pages[p][1].astype(np.float32) / 255)) for (p, v), y in inputs.items()])


@torch.inference_mode()
def latent_shuffle(model, pages, val_ids, inputs, per_page=4):
    """Ratio of MSE with latent codes swapped across different clean pages to the correct MSE.

    Branch and skip still receive the right input, so a ratio of 1.0 means the latent is ignored.
    One page per distinct clean image is used, so codes are never swapped between copies.
    """
    model.eval(); dev = next(model.parameters()).device; seen, yy, xx = set(), [], []
    for p in val_ids:
        key = hashlib.sha256(pages[p][1].tobytes()).hexdigest()
        if key in seen: continue
        seen.add(key)
        y, x = tile(inputs[(p, 'moderate')])[0], tile(pages[p][1])[0]
        for k in np.argsort(-(x < 128).mean(axis=(1, 2)))[:per_page]: yy.append(y[k]); xx.append(x[k])
    y = torch.from_numpy(np.stack(yy))[:, None].to(dev, dtype=torch.float32) / 255
    x = torch.from_numpy(np.stack(xx))[:, None].to(dev, dtype=torch.float32) / 255
    mu, lv = model.encode(y)
    err = lambda m: float((model.decode(m, y) - x).square().mean())
    correct, shuffled = err(mu), err(mu.roll(per_page, 0))
    kl = (-.5 * (1 + lv - mu.square() - lv.exp())).mean((0, 2, 3)).cpu().numpy()
    return dict(correct_mse=correct, shuffled_mse=shuffled, zero_mse=err(torch.zeros_like(mu)),
                shuffle_ratio=shuffled / correct, kl_mean=float(kl.mean()), kl_channels=kl.round(4).tolist())


# ---------------------------------------------------------------- training

def train_one(name, seed, pages, splits, inputs, out, epochs=40, log=print):
    """Train one variant; completed runs are reloaded from `out` so a run can resume."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True); path = out / f'{name}_seed{seed}.pt'
    build = MODELS[name][0]
    if path.exists():
        c = torch.load(path, map_location='cpu', weights_only=True)
        if c['epochs'] == epochs:
            m = build(); m.load_state_dict(c['state']); return m.to(DEVICE).eval(), c
    seed_all(seed); initial = {k: v.clone() for k, v in build().state_dict().items()}
    seed_all(seed); m = build(); m.load_state_dict(initial); m.to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr=LR); best = float('inf'); state = None; hist = []; t0 = time.time(); best_epoch = 0
    for ep in range(1, epochs + 1):
        m.train(); tot = n = 0
        for y, x in epoch_data(pages, splits['train'], seed, ep):
            y = y.to(DEVICE, dtype=torch.float32) / 255; x = x.to(DEVICE, dtype=torch.float32) / 255
            opt.zero_grad(set_to_none=True); pred, mu, lv = m(y); loss = (pred - x).square().mean()
            if mu is not None: loss = loss + BETA * (-.5 * (1 + lv - mu.square() - lv.exp())).mean()
            if not torch.isfinite(loss): raise RuntimeError('Non-finite training loss')
            loss.backward(); opt.step(); tot += loss.item() * len(y); n += len(y)
        row = dict(model=name, seed=seed, epoch=ep, train_loss=tot / n)
        if ep == 1 or ep % VAL_EVERY == 0 or ep == epochs:
            score = float(evaluate(lambda y: restore(y, m), inputs, pages).gradient_mae.mean()); row['val_gradient_mae'] = score
            if score < best:
                best, best_epoch = score, ep; state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        hist.append(row)
    c = dict(name=name, seed=seed, epochs=epochs, best_epoch=best_epoch, val_gradient_mae=best, params=count_params(m),
             seconds=time.time() - t0, state=state, history=hist)
    torch.save(c, path)
    log(f'{name:14s} seed {seed} params {c["params"]:6d} best epoch {best_epoch:2d} val_grad {best:.5f} ({c["seconds"]:.0f}s)', flush=True)
    m.load_state_dict(state)
    return m.to(DEVICE).eval(), c


# ---------------------------------------------------------------- OCR

def normalize(s): return ' '.join(s.split()).lower()


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1): cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def ocr_image(a):
    import pytesseract
    return pytesseract.image_to_string(Image.fromarray(np.rint(np.clip(a, 0, 1) * 255).astype(np.uint8)), lang='eng', config='--psm 6')


def ocr_scores(ref_text, raw):
    ref, text = normalize(ref_text), normalize(raw)
    rn, pn = Counter(re.findall(r'\d+', ref)), Counter(re.findall(r'\d+', text))
    return dict(char_edits=edit_distance(ref, text), ref_chars=len(ref), word_edits=edit_distance(ref.split(), text.split()),
                ref_words=len(ref.split()), num_hits=sum((rn & pn).values()), num_total=sum(rn.values()))


def ocr_run(restored, workers=8):
    """restored: list of dicts with 'image', 'ref' and label columns. Returns scored rows."""
    with ThreadPoolExecutor(workers) as ex:
        raws = list(ex.map(lambda r: ocr_image(r['image']), restored))
    return pd.DataFrame([dict({k: v for k, v in r.items() if k not in ('image', 'ref')}, **ocr_scores(r['ref'], t)) for r, t in zip(restored, raws)])


def ocr_summary(df, by):
    g = df.groupby(by)[['char_edits', 'ref_chars', 'word_edits', 'ref_words', 'num_hits', 'num_total']].sum()
    return pd.DataFrame({'CER': g.char_edits / g.ref_chars, 'WER': g.word_edits / g.ref_words, 'number_acc': g.num_hits / g.num_total})


def load_dev_ocr():
    """OCR pages from the latest notebook-01 run. Already examined, so development data only."""
    run = sorted(d for d in (ROOT / 'data/synthetic').glob('phase3_*') if (d / 'manifest.csv').exists())[-1]
    out = []
    for _, r in pd.read_csv(run / 'manifest.csv').iterrows():
        out.append(dict(page_id=r.page_id, variant=r.variant, y=read_gray(run / 'degraded' / f'{r.page_id}_{r.variant}.png'),
                        clean=read_gray(run / 'clean' / f'{r.page_id}.png'), ref=(run / 'transcripts' / f'{r.page_id}.txt').read_text()))
    return out


# ---------------------------------------------------------------- fresh holdout

HOLDOUT_SENTENCES = [
    'Deliver the sealed crates to the north warehouse before noon.', 'Engine pressure rose quickly during the second trial.',
    'The committee postponed its vote until further evidence arrives.', 'Fresh water samples were collected along the river bank.',
    'Every technician must sign the log after each inspection.', 'Harvest yields declined because of late spring frost.',
    'The museum acquired twelve paintings from a private lender.', 'Passengers should keep their tickets until the journey ends.',
    'Voltage readings exceeded the expected limit twice.', 'A quiet street market opens beside the old clock tower.',
    'Please return the enclosed form with a copy of your receipt.', 'Weekly fuel expenses are listed in the table below.']
HOLDOUT_VARIANTS = ['mild', 'moderate', 'severe', 'stained']


def make_holdout(n=30, key='holdout-final', sentences=None):
    """New text, new fonts, new seed keys, plus a stained-background condition unseen in training."""
    from matplotlib.font_manager import FontProperties, findfont
    fonts = [findfont(FontProperties(family=f, style=s), fallback_to_default=False)
             for f, s in [('DejaVu Sans Mono', 'normal'), ('STIXGeneral', 'normal'), ('STIXGeneral', 'italic'), ('DejaVu Serif', 'italic')]]
    out = []
    for i in range(n):
        sentences = sentences or HOLDOUT_SENTENCES
        r = rng_for(20261201, key, i); pid = f'hold_{i:03d}'
        im = Image.new('L', (768, 1024), 255); draw = ImageDraw.Draw(im); font = ImageFont.truetype(fonts[i % 4], int(r.integers(18, 26)))
        lines = [f'Invoice {int(r.integers(1000, 99999))}', f'Dated {int(r.integers(1, 29))}/{int(r.integers(1, 13))}/{int(r.integers(1980, 2026))}', '']
        for s in r.permutation(len(sentences))[:7]:
            lines += [sentences[s], f'Code {int(r.integers(100, 9999))}, total {int(r.integers(10, 9999))}.{int(r.integers(10, 100))}', '']
        wrapped = []
        for line in lines:
            cur = ''
            for w in line.split():
                t = (cur + ' ' + w).strip()
                if cur and draw.textlength(t, font=font) > 680: wrapped.append(cur); cur = w
                else: cur = t
            wrapped.append(cur)
        sp = min(32, 930 // len(wrapped)); assert sp >= font.size, 'Text layout too dense'
        for j, line in enumerate(wrapped): draw.text((44, 40 + j * sp), line, font=font, fill=0)
        clean = np.asarray(im, dtype=np.uint8); ref = '\n'.join(wrapped)
        for v in HOLDOUT_VARIANTS:
            g = rng_for(20261201, key + '-deg', pid, v)
            if v == 'stained':
                a = np.asarray(Image.fromarray(clean).filter(ImageFilter.GaussianBlur(.6)), np.float32) / 255
                f = gaussian_filter(g.normal(size=clean.shape), 60); f = (f - f.min()) / (f.max() - f.min())
                y = np.rint(np.clip(a * (1 - .5 * f) + g.normal(0, .02, a.shape), 0, 1) * 255).astype(np.uint8)
            else:
                a, b, c, d = RANGES[v]; y = degrade(clean, float(g.uniform(a, b)), float(g.uniform(c, d)), g)
            out.append(dict(page_id=pid, variant=v, y=y, clean=clean, ref=ref))
    return out


def paired_bootstrap(df, a, b, value, n=5000, seed=0):
    """Mean of (a - b) with a 95% interval from resampling pages; seeds and conditions averaged within page."""
    q = df.groupby(['page_id', 'method'])[value].mean().unstack(); d = (q[a] - q[b]).to_numpy()
    r = np.random.default_rng(seed); m = d[r.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
