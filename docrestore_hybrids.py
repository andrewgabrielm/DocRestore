"""VAE hybrids that must use their latent. Data, metrics and tiling come from docrestore_ablation."""
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn
from torch.nn import functional as F

import docrestore_ablation as A


def gauss(mu, lv): return mu + torch.exp(.5 * lv) * torch.randn_like(mu)
def kl_std(mu, lv): return -.5 * (1 + lv - mu.square() - lv.exp())
def conv(i, o, d=1, s=1): return nn.Conv2d(i, o, 3, s, d, dilation=d)


class HiResVAE(nn.Module):
    """Residual VAE with one downsampling step: z is (latent, 64, 64) per patch. No bypass except y + correction."""
    def __init__(self, latent=8, ch=16):
        super().__init__()
        self.enc = nn.Sequential(conv(1, ch), nn.ReLU(), conv(ch, ch, 2), nn.ReLU(), conv(ch, ch, 1, 2), nn.ReLU())
        self.mu, self.logvar = nn.Conv2d(ch, latent, 1), nn.Conv2d(ch, latent, 1)
        self.dec = nn.Sequential(nn.ConvTranspose2d(latent, ch, 4, 2, 1), nn.ReLU(), conv(ch, ch, 2), nn.ReLU(), conv(ch, 1))
    def encode(self, y):
        h = self.enc(y); return self.mu(h), self.logvar(h).clamp(-10, 10)
    def decode(self, z, y): return (y + torch.tanh(self.dec(z))).clamp(0, 1)
    def forward(self, y):
        mu, lv = self.encode(y); return self.decode(gauss(mu, lv) if self.training else mu, y), mu, lv
    def loss(self, y, x, ep):
        p, mu, lv = self(y); return (p - x).square().mean() + A.BETA * kl_std(mu, lv).mean()


class DetailFB(A.DetailVAE):
    """DetailVAE (size-matched) with KL warm-up, free bits per channel and random branch dropout."""
    def __init__(self, free=.25, drop=.3, warm=10):
        super().__init__(enc=(8, 16), dec=(8, 8), branch=13); self.free, self.drop, self.warm = free, drop, warm
    def decode(self, z, y):
        u = F.relu(self.up2(F.relu(self.up1(z)))); b = self.branch(y)
        if self.training: b = b * (torch.rand(len(y), 1, 1, 1, device=y.device) >= self.drop)
        return (y + torch.tanh(self.out(torch.cat([u, b], 1)))).clamp(0, 1)
    def loss(self, y, x, ep):
        p, mu, lv = self(y); kl = kl_std(mu, lv).mean((0, 2, 3)).clamp(min=self.free).mean()
        return (p - x).square().mean() + A.BETA * min(1, ep / self.warm) * kl


class CVAE(nn.Module):
    """Conditional VAE: posterior q(z|y,x) for training, learned prior p(z|y) for inference, CNN branch on y."""
    def __init__(self, ch=16, latent=4):
        super().__init__()
        mk = lambda c: nn.Sequential(conv(c, 8, 1, 2), nn.ReLU(), conv(8, 16, 1, 2), nn.ReLU(), nn.Conv2d(16, 2 * latent, 1))
        self.prior, self.post = mk(1), mk(2)
        self.branch = nn.Sequential(conv(1, ch), nn.ReLU(), conv(ch, ch, 2), nn.ReLU(), conv(ch, ch, 4), nn.ReLU())
        self.up = nn.Sequential(nn.ConvTranspose2d(latent, 16, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(16, 8, 4, 2, 1), nn.ReLU())
        self.out = conv(8 + ch, 1)
    def _split(self, h):
        mu, lv = h.chunk(2, 1); return mu, lv.clamp(-10, 10)
    def encode(self, y): return self._split(self.prior(y))
    def decode(self, z, y): return (y + torch.tanh(self.out(torch.cat([self.up(z), self.branch(y)], 1)))).clamp(0, 1)
    def forward(self, y):
        mu, lv = self.encode(y); return self.decode(mu, y), mu, lv
    def loss(self, y, x, ep):
        mp, lp = self.encode(y); mq, lq = self._split(self.post(torch.cat([y, x], 1)))
        kl = .5 * (lp - lq + (lq.exp() + (mq - mp).square()) / lp.exp() - 1).mean()
        # Posterior term teaches z to carry target information; prior-mean term keeps inference accurate.
        return .5 * (self.decode(gauss(mq, lq), y) - x).square().mean() + .5 * (self.decode(mp, y) - x).square().mean() + A.BETA * kl


class HiResHetVAE(nn.Module):
    """Heteroscedastic HiResVAE: 8x64x64 latent + predicted per-pixel log-variance for calibrated uncertainty."""
    def __init__(self, latent=8, ch=16):
        super().__init__()
        self.enc = nn.Sequential(conv(1, ch), nn.ReLU(), conv(ch, ch, 2), nn.ReLU(), conv(ch, ch, 1, 2), nn.ReLU())
        self.mu, self.logvar = nn.Conv2d(ch, latent, 1), nn.Conv2d(ch, latent, 1)
        self.dec = nn.Sequential(nn.ConvTranspose2d(latent, ch, 4, 2, 1), nn.ReLU(), conv(ch, ch, 2), nn.ReLU(), conv(ch, 2))
    def encode(self, y):
        h = self.enc(y); return self.mu(h), self.logvar(h).clamp(-10, 10)
    def decode_with_var(self, z, y):
        r, log_v = self.dec(z).chunk(2, 1)
        pred = (y + torch.tanh(r)).clamp(0, 1)
        return pred, torch.exp(log_v.clamp(-10.0, 2.0))
    def decode(self, z, y):
        return self.decode_with_var(z, y)[0]
    def forward(self, y):
        mu, lv = self.encode(y); return self.decode(gauss(mu, lv) if self.training else mu, y), mu, lv
    def loss(self, y, x, ep):
        mu, lv = self.encode(y)
        z = gauss(mu, lv)
        r, log_v = self.dec(z).chunk(2, 1)
        log_v = log_v.clamp(-10.0, 2.0)
        pred = (y + torch.tanh(r)).clamp(0, 1)
        nll = 0.5 * (torch.exp(-log_v) * (pred - x).square() + log_v).mean()
        return nll + A.BETA * kl_std(mu, lv).mean()


HYBRIDS = {'hires_lat4': lambda: HiResVAE(4), 'hires_lat8': lambda: HiResVAE(8), 'hires_het': lambda: HiResHetVAE(8), 'detail_fb': DetailFB, 'cvae': CVAE}


@torch.inference_mode()
def diagnostics(m, pages, val_ids, inputs, samples=16):
    """Latent use plus whether sampling spread tracks real error (Spearman, dark/edge region pixels included)."""
    d = A.latent_shuffle(m, pages, val_ids, inputs); dev = next(m.parameters()).device; seen, yy, xx = set(), [], []
    for p in val_ids:
        k = pages[p][1].tobytes()
        if k in seen: continue
        seen.add(k); y, x = A.tile(inputs[(p, 'moderate')])[0], A.tile(pages[p][1])[0]
        i = np.argsort(-(x < 128).mean(axis=(1, 2)))[:4]; yy.append(y[i]); xx.append(x[i])
    t = lambda a: torch.from_numpy(np.concatenate(a))[:, None].to(dev, dtype=torch.float32) / 255
    y, x = t(yy), t(xx); torch.manual_seed(0); mu, lv = m.encode(y)
    s = torch.stack([m.decode(gauss(mu, lv), y) for _ in range(samples)]); std = s.std(0); err = (m.decode(mu, y) - x).abs()
    d.update(sample_std=float(std.mean()), err_std_spearman=float(spearmanr(std.cpu().numpy().ravel(), err.cpu().numpy().ravel()).statistic),
             avg16_mse=float((s.mean(0) - x).square().mean()))
    if isinstance(m, CVAE):
        mq, _ = m._split(m.post(torch.cat([y, x], 1))); d['posterior_mse'] = float((m.decode(mq, y) - x).square().mean())
    return d


def train(name, seed, pages, splits, inputs, out, epochs=40):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); path = out / f'{name}_seed{seed}.pt'; build = HYBRIDS[name]
    if path.exists():
        c = torch.load(path, map_location='cpu', weights_only=True)
        if c['epochs'] == epochs:
            m = build(); m.load_state_dict(c['state']); return m.to(A.DEVICE).eval(), c
    A.seed_all(seed); m = build().to(A.DEVICE); opt = torch.optim.Adam(m.parameters(), lr=A.LR); best = math.inf; t0 = time.time()
    for ep in range(1, epochs + 1):
        m.train()
        for y, x in A.epoch_data(pages, splits['train'], seed, ep):
            y = y.to(A.DEVICE, dtype=torch.float32) / 255; x = x.to(A.DEVICE, dtype=torch.float32) / 255
            opt.zero_grad(set_to_none=True); l = m.loss(y, x, ep)
            if not torch.isfinite(l): raise RuntimeError('Non-finite training loss')
            l.backward(); opt.step()
        if ep == 1 or ep % A.VAL_EVERY == 0:
            score = float(A.evaluate(lambda v: A.restore(v, m), inputs, pages).gradient_mae.mean())
            if score < best: best, be = score, ep; state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    c = dict(name=name, seed=seed, epochs=epochs, best_epoch=be, val_gradient_mae=best, params=A.count_params(m), seconds=time.time() - t0, state=state)
    torch.save(c, path); m.load_state_dict(state); return m.to(A.DEVICE).eval(), c


# ---------------------------------------------------------------- sampling and uncertainty

HOLDOUT3_SENTENCES = [
    'Store the frozen samples below minus twenty degrees.', 'The bridge closed for repairs after the storm last winter.',
    'Signed copies must reach the registry within five days.', 'Average rainfall doubled across the eastern valley.',
    'The orchestra rehearsed the final movement twice on Friday.', 'Replace the filter cartridge when the warning light flashes.',
    'Our auditors found three duplicated payments in March.', 'Lunch will be served in the hall beside the library.',
    'The pilot reported light turbulence over the mountains.', 'Each parcel carries a barcode and a handwritten label.',
    'Visitors may photograph the garden but not the gallery.', 'The quarterly review lists every pending maintenance task.']


@torch.inference_mode()
def restore_samples(image, model, n=8, seed=0):
    """Posterior-mean restoration plus n sampled restorations; returns (mean_pred, per-pixel std).

    For heteroscedastic models (decode_with_var), combines epistemic latent sample variance
    with predicted aleatoric pixel variance.
    """
    dev = next(model.parameters()).device; model.eval(); torch.manual_seed(seed)
    patches, pos, shape = A.tile(image); h, w = image.shape
    tot = np.zeros((n + 1, *shape), np.float32); cnt = np.zeros(shape, np.float32)
    has_var = hasattr(model, 'decode_with_var')
    var_tot = np.zeros(shape, np.float32) if has_var else None
    for s in range(0, len(pos), A.BATCH):
        y = torch.from_numpy(patches[s:s + A.BATCH])[:, None].to(dev, dtype=torch.float32) / 255
        mu, lv = model.encode(y)
        if has_var:
            outs = [model.decode(mu, y)]
            vsum = torch.zeros_like(y)
            for _ in range(n):
                p, v = model.decode_with_var(gauss(mu, lv), y)
                outs.append(p); vsum += v
            o = torch.stack(outs)[:, :, 0].cpu().numpy()
            vm = (vsum / n)[:, 0].cpu().numpy()
            for k, (i, j) in enumerate(pos[s:s + A.BATCH]):
                tot[:, i:i + A.PATCH, j:j + A.PATCH] += o[:, k]
                var_tot[i:i + A.PATCH, j:j + A.PATCH] += vm[k]
                cnt[i:i + A.PATCH, j:j + A.PATCH] += 1
        else:
            outs = [model.decode(mu, y)] + [model.decode(gauss(mu, lv), y) for _ in range(n)]
            o = torch.stack(outs)[:, :, 0].cpu().numpy()
            for k, (i, j) in enumerate(pos[s:s + A.BATCH]):
                tot[:, i:i + A.PATCH, j:j + A.PATCH] += o[:, k]; cnt[i:i + A.PATCH, j:j + A.PATCH] += 1
    out = (tot / cnt)[:, :h, :w]
    epistemic_var = out[1:].var(0)
    if has_var:
        aleatoric_var = (var_tot / cnt)[:h, :w]
        return out[0], np.sqrt(epistemic_var + aleatoric_var)
    return out[0], np.sqrt(epistemic_var)


def auroc(score, label):
    """Probability that a randomly chosen positive pixel scores above a negative one (ties count half)."""
    from scipy.stats import rankdata
    label = label.astype(bool); npos = label.sum(); nneg = len(label) - npos
    if npos == 0 or nneg == 0: return float('nan')
    r = rankdata(score); return float((r[label].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def uncertainty_rows(pred, std, clean, rng, k=20000, wrong=.25, edge_frac=.1):
    """Does sample spread flag wrong pixels, and does it add anything beyond edge strength?

    wrong: |prediction - clean| > 0.25. Edge baseline: gradient magnitude of the prediction.
    Coverage: share of pixels whose clean value lies within prediction ± 2 sample std (scale-aware,
    so an inactive latent with near-zero spread cannot pass). Within-edge AUROCs use only the sampled pixels in the top 10% by edge strength (ties broken randomly).
    """
    from scipy.ndimage import sobel
    edge = np.hypot(sobel(pred, 0), sobel(pred, 1)); bad = np.abs(pred - clean.astype(np.float32) / 255) > wrong
    idx = rng.choice(pred.size, min(k, pred.size), replace=False)
    s, e, b = std.ravel()[idx], edge.ravel()[idx], bad.ravel()[idx]
    top = np.zeros(len(e), bool); top[np.lexsort((rng.random(len(e)), -e))[:int(len(e) * edge_frac)]] = True
    err = np.abs(pred - clean.astype(np.float32) / 255).ravel()[idx]; cover = 2 * s >= err
    return dict(wrong_rate=float(b.mean()), wrong_rate_in_edges=float(b[top].mean()),
                coverage_all=float(cover.mean()), coverage_wrong=float(cover[b].mean()) if b.any() else float('nan'),
                std_wrong=float(s[b].mean()) if b.any() else float('nan'), std_right=float(s[~b].mean()), auroc_std=auroc(s, b), auroc_edge=auroc(e, b),
                auroc_std_in_edges=auroc(s[top], b[top]), auroc_edge_in_edges=auroc(e[top], b[top]))


def page_bootstrap(df, value, n=5000, seed=0):
    """Mean of `value` with a 95% interval from resampling pages (conditions averaged within page)."""
    d = df.groupby('page_id')[value].mean().to_numpy(); r = np.random.default_rng(seed)
    m = d[r.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def abstention_rows(pred, std, clean, wrong=0.25, fracs=(0.0, 0.05, 0.1, 0.2)):
    """Remaining wrong-pixel rate and MSE after abstaining on the highest-uncertainty pixels vs edge baseline."""
    from scipy.ndimage import sobel
    c = clean.astype(np.float32) / 255
    sq = (pred - c).ravel() ** 2
    bad = (np.abs(pred - c) > wrong).ravel()
    edge = np.hypot(sobel(pred, 0), sobel(pred, 1)).ravel()
    s = std.ravel()
    ord_std = np.argsort(s)
    ord_edge = np.argsort(edge)
    rows = []
    for f in fracs:
        keep = max(1, int(len(s) * (1.0 - f)))
        ks, ke = ord_std[:keep], ord_edge[:keep]
        rows.append(dict(abstain_frac=f, wrong_rate_std=float(bad[ks].mean()), mse_std=float(sq[ks].mean()),
                         wrong_rate_edge=float(bad[ke].mean()), mse_edge=float(sq[ke].mean())))
    return rows
