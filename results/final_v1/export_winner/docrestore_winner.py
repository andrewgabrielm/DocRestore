import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BETA = 0.001

def gauss(mu, lv):
    return mu + torch.exp(.5 * lv) * torch.randn_like(mu)

def kl_std(mu, lv):
    return -.5 * (1 + lv - mu.square() - lv.exp())

def conv(i, o, d=1, s=1):
    return nn.Conv2d(i, o, 3, s, d, dilation=d)


class VAE(nn.Module):
    # Original DocRestore VAE: baseline (residual=False) or residual (residual=True).
    def __init__(self, residual=False):
        super().__init__()
        self.residual = residual
        self.enc = nn.Sequential(nn.Conv2d(1, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU())
        self.mu, self.logvar = nn.Conv2d(32, 4, 1), nn.Conv2d(32, 4, 1)
        self.dec = nn.Sequential(nn.ConvTranspose2d(4, 16, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(16, 1, 4, 2, 1))
    def encode(self, y):
        h = self.enc(y); return self.mu(h), self.logvar(h).clamp(-10, 10)
    def decode(self, z, y):
        r = self.dec(z)
        return (y + torch.tanh(r)).clamp(0, 1) if self.residual else torch.sigmoid(r)
    def forward(self, y):
        mu, lv = self.encode(y)
        return self.decode(gauss(mu, lv) if self.training else mu, y), mu, lv
    def loss(self, y, x, epoch):
        p, mu, lv = self(y); return (p - x).square().mean() + BETA * kl_std(mu, lv).mean()


class PlainCNN(nn.Module):
    # Deterministic full-resolution dilated residual CNN (non-generative control).
    def __init__(self, ch=16):
        super().__init__()
        layers = [nn.Conv2d(1, ch, 3, padding=1), nn.ReLU()]
        for d in (2, 4): layers += [nn.Conv2d(ch, ch, 3, padding=d, dilation=d), nn.ReLU()]
        self.net = nn.Sequential(*layers, nn.Conv2d(ch, 1, 3, padding=1))
    def forward(self, y):
        return (y + torch.tanh(self.net(y))).clamp(0, 1), None, None
    def loss(self, y, x, epoch):
        return (self(y)[0] - x).square().mean()


def upsampler(cin, cout, resize):
    if resize: return nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'), nn.Conv2d(cin, cout, 3, padding=1))
    return nn.ConvTranspose2d(cin, cout, 4, 2, 1)


class DetailVAE(nn.Module):
    # Residual VAE plus a full-resolution dilated branch; options add one change each.
    def __init__(self, enc=(16, 32), dec=(16, 8), branch=16, latent=4, skip=False, resize=False, gate=False):
        super().__init__()
        self.skip, self.gate = skip, gate
        self.enc1, self.enc2 = nn.Conv2d(1, enc[0], 3, 2, 1), nn.Conv2d(enc[0], enc[1], 3, 2, 1)
        self.mu, self.logvar = nn.Conv2d(enc[1], latent, 1), nn.Conv2d(enc[1], latent, 1)
        self.up1 = upsampler(latent, dec[0], resize)
        self.up2 = upsampler(dec[0] + (enc[0] if skip else 0), dec[1], resize)
        layers = [nn.Conv2d(1, branch, 3, padding=1), nn.ReLU()]
        for d in (2, 4): layers += [nn.Conv2d(branch, branch, 3, padding=d, dilation=d), nn.ReLU()]
        self.branch = nn.Sequential(*layers)
        self.out = nn.Conv2d(dec[1] + branch, 2 if gate else 1, 3, padding=1)
    def encode(self, y):
        h = F.relu(self.enc2(F.relu(self.enc1(y)))); return self.mu(h), self.logvar(h).clamp(-10, 10)
    def decode(self, z, y):
        u = F.relu(self.up1(z))
        if self.skip: u = torch.cat([u, F.relu(self.enc1(y))], 1)
        o = self.out(torch.cat([F.relu(self.up2(u)), self.branch(y)], 1))
        r = torch.tanh(o[:, :1])
        if self.gate: r = r * torch.sigmoid(o[:, 1:])
        return (y + r).clamp(0, 1)
    def forward(self, y):
        mu, lv = self.encode(y)
        return self.decode(gauss(mu, lv) if self.training else mu, y), mu, lv
    def loss(self, y, x, epoch):
        p, mu, lv = self(y); return (p - x).square().mean() + BETA * kl_std(mu, lv).mean()


class DetailFB(DetailVAE):
    # Size-matched DetailVAE with KL warm-up, free bits per channel and random branch dropout.
    def __init__(self, free=.25, drop=.3, warm=10):
        super().__init__(enc=(8, 16), dec=(8, 8), branch=13); self.free, self.drop, self.warm = free, drop, warm
    def decode(self, z, y):
        u = F.relu(self.up2(F.relu(self.up1(z)))); b = self.branch(y)
        if self.training: b = b * (torch.rand(len(y), 1, 1, 1, device=y.device) >= self.drop)
        return (y + torch.tanh(self.out(torch.cat([u, b], 1)))).clamp(0, 1)
    def loss(self, y, x, epoch):
        p, mu, lv = self(y); kl = kl_std(mu, lv).mean((0, 2, 3)).clamp(min=self.free).mean()
        return (p - x).square().mean() + BETA * min(1, epoch / self.warm) * kl


class HiResVAE(nn.Module):
    # Residual VAE with one downsampling step: z is (latent, 64, 64). No bypass except y + correction.
    def __init__(self, latent=8, ch=16):
        super().__init__()
        self.enc = nn.Sequential(conv(1, ch), nn.ReLU(), conv(ch, ch, 2), nn.ReLU(), conv(ch, ch, 1, 2), nn.ReLU())
        self.mu, self.logvar = nn.Conv2d(ch, latent, 1), nn.Conv2d(ch, latent, 1)
        self.dec = nn.Sequential(nn.ConvTranspose2d(latent, ch, 4, 2, 1), nn.ReLU(), conv(ch, ch, 2), nn.ReLU(), conv(ch, 1))
    def encode(self, y):
        h = self.enc(y); return self.mu(h), self.logvar(h).clamp(-10, 10)
    def decode(self, z, y):
        return (y + torch.tanh(self.dec(z))).clamp(0, 1)
    def forward(self, y):
        mu, lv = self.encode(y)
        return self.decode(gauss(mu, lv) if self.training else mu, y), mu, lv
    def loss(self, y, x, epoch):
        p, mu, lv = self(y); return (p - x).square().mean() + BETA * kl_std(mu, lv).mean()


class HiResHetVAE(nn.Module):
    # HiResVAE that also predicts per-pixel log-variance, trained with Gaussian NLL + beta KL.
    def __init__(self, latent=8, ch=16):
        super().__init__()
        self.enc = nn.Sequential(conv(1, ch), nn.ReLU(), conv(ch, ch, 2), nn.ReLU(), conv(ch, ch, 1, 2), nn.ReLU())
        self.mu, self.logvar = nn.Conv2d(ch, latent, 1), nn.Conv2d(ch, latent, 1)
        self.dec = nn.Sequential(nn.ConvTranspose2d(latent, ch, 4, 2, 1), nn.ReLU(), conv(ch, ch, 2), nn.ReLU(), conv(ch, 2))
    def encode(self, y):
        h = self.enc(y); return self.mu(h), self.logvar(h).clamp(-10, 10)
    def decode_with_var(self, z, y):
        r, log_v = self.dec(z).chunk(2, 1)
        return (y + torch.tanh(r)).clamp(0, 1), torch.exp(log_v.clamp(-10., 2.))
    def decode(self, z, y):
        return self.decode_with_var(z, y)[0]
    def forward(self, y):
        mu, lv = self.encode(y)
        return self.decode(gauss(mu, lv) if self.training else mu, y), mu, lv
    def loss(self, y, x, epoch):
        mu, lv = self.encode(y); r, log_v = self.dec(gauss(mu, lv)).chunk(2, 1); log_v = log_v.clamp(-10., 2.)
        pred = (y + torch.tanh(r)).clamp(0, 1)
        return 0.5 * (torch.exp(-log_v) * (pred - x).square() + log_v).mean() + BETA * kl_std(mu, lv).mean()


class CVAE(nn.Module):
    # Conditional VAE: posterior q(z|y,x) in training, learned prior p(z|y) at inference, CNN branch on y.
    def __init__(self, ch=16, latent=4):
        super().__init__()
        mk = lambda c: nn.Sequential(conv(c, 8, 1, 2), nn.ReLU(), conv(8, 16, 1, 2), nn.ReLU(), nn.Conv2d(16, 2 * latent, 1))
        self.prior, self.post = mk(1), mk(2)
        self.branch = nn.Sequential(conv(1, ch), nn.ReLU(), conv(ch, ch, 2), nn.ReLU(), conv(ch, ch, 4), nn.ReLU())
        self.up = nn.Sequential(nn.ConvTranspose2d(latent, 16, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(16, 8, 4, 2, 1), nn.ReLU())
        self.out = conv(8 + ch, 1)
    def _split(self, h):
        mu, lv = h.chunk(2, 1); return mu, lv.clamp(-10, 10)
    def encode(self, y):
        return self._split(self.prior(y))
    def decode(self, z, y):
        return (y + torch.tanh(self.out(torch.cat([self.up(z), self.branch(y)], 1)))).clamp(0, 1)
    def forward(self, y):
        mu, lv = self.encode(y); return self.decode(mu, y), mu, lv
    def loss(self, y, x, epoch):
        mp, lp = self.encode(y); mq, lq = self._split(self.post(torch.cat([y, x], 1)))
        kl = .5 * (lp - lq + (lq.exp() + (mq - mp).square()) / lp.exp() - 1).mean()
        return .5 * (self.decode(gauss(mq, lq), y) - x).square().mean() + .5 * (self.decode(mp, y) - x).square().mean() + BETA * kl


BUILDERS = {
    'baseline': lambda: VAE(False), 'residual': lambda: VAE(True), 'cnn': lambda: PlainCNN(),
    'detail': lambda: DetailVAE(), 'detail_small': lambda: DetailVAE(enc=(8, 16), dec=(8, 8), branch=13),
    'detail_skip': lambda: DetailVAE(skip=True), 'detail_lat8': lambda: DetailVAE(latent=8),
    'detail_resize': lambda: DetailVAE(resize=True), 'detail_gate': lambda: DetailVAE(gate=True),
    'detail_fb': lambda: DetailFB(), 'hires_lat4': lambda: HiResVAE(4), 'hires_lat8': lambda: HiResVAE(8),
    'hires_het': lambda: HiResHetVAE(8), 'cvae': lambda: CVAE(),
}


@torch.inference_mode()
def restore_document(image, model, patch=128, stride=96, batch=32, device='cpu'):
    # Grayscale uint8 page -> restored float32 page in [0, 1], same size, using overlapping tiles.
    a = np.asarray(image)
    if a.ndim != 2 or a.dtype != np.uint8: raise ValueError('Expected a grayscale uint8 image')
    h, w = a.shape
    ph = patch + math.ceil(max(0, h - patch) / stride) * stride
    pw = patch + math.ceil(max(0, w - patch) / stride) * stride
    padded = np.pad(a, ((0, ph - h), (0, pw - w)), constant_values=255)
    pos = [(i, j) for i in range(0, ph - patch + 1, stride) for j in range(0, pw - patch + 1, stride)]
    total = np.zeros((ph, pw), np.float32); count = np.zeros_like(total)
    model.to(device).eval()
    for s in range(0, len(pos), batch):
        coords = pos[s:s + batch]
        t = torch.from_numpy(np.stack([padded[i:i + patch, j:j + patch] for i, j in coords]))[:, None].to(device, dtype=torch.float32) / 255
        out = model(t)[0][:, 0].cpu().numpy()
        for p, (i, j) in zip(out, coords):
            total[i:i + patch, j:j + patch] += p; count[i:i + patch, j:j + patch] += 1
    return (total / count)[:h, :w]
