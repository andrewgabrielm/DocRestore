# PyTorch modules used by both VAE variants.
import torch
from torch import nn

class VAE(nn.Module):
    def __init__(self, residual=False):
        super().__init__()
        # The flag switches only the output reconstruction rule.
        self.residual = residual
        # Two stride-2 convolutions reduce 128 × 128 to 32 × 32 and expand channels.
        self.enc = nn.Sequential(nn.Conv2d(1,16,3,2,1), nn.ReLU(),
                                 nn.Conv2d(16,32,3,2,1), nn.ReLU())
        # Separate 1 × 1 convolution heads estimate the latent mean and log variance.
        self.mu = nn.Conv2d(32,4,1)
        self.logvar = nn.Conv2d(32,4,1)
        # Transposed convolutions upsample the four-channel spatial latent back to input size.
        self.dec = nn.Sequential(nn.ConvTranspose2d(4,16,4,2,1), nn.ReLU(),
                                 nn.ConvTranspose2d(16,1,4,2,1))
    # Encode the degraded image into the Gaussian posterior parameters.
    def encode(self, y):
        h = self.enc(y)
        # Clamp log variance for stable exponentiation during sampling.
        return self.mu(h), self.logvar(h).clamp(-10,10)
    # Decode the latent to one raw output channel.
    def decode(self, z, y):
        r = self.dec(z)
        # Residual: add signed tanh correction to y; baseline: predict intensity via sigmoid.
        return (y + torch.tanh(r)).clamp(0,1) if self.residual else torch.sigmoid(r)
    # Run the encoder, latent reparameterization and decoder.
    def forward(self, y):
        mu, lv = self.encode(y)
        # Sample z during training; use the posterior mean during deterministic evaluation.
        z = mu + torch.exp(.5*lv)*torch.randn_like(mu) if self.training else mu
        return self.decode(z,y),mu,lv
