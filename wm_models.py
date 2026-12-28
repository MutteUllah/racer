"""The world model: Vision (convolutional VAE) and Memory (GRU + mixture density head).

There is no controller, policy or value function here. The reward head predicts
the reward as one more property of the dynamics; nothing ever maximises it.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

Z = 16          # latent dimensions
H = 64          # GRU hidden units
K = 5           # mixture components per latent dimension
LOG_2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------- Vision (V)
class VAE(nn.Module):
    """64x64x3 frame <-> 16 numbers."""

    def __init__(self, z=Z):
        super().__init__()
        self.enc = nn.Sequential(                                  # 3 x 64 x 64
            nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(),                  # 32 x 32 x 32
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),                 # 64 x 16 x 16
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),                # 128 x 8 x 8
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU())               # 256 x 4 x 4
        self.fc_mu = nn.Linear(256 * 4 * 4, z)
        self.fc_logvar = nn.Linear(256 * 4 * 4, z)
        self.fc_dec = nn.Linear(z, 256 * 4 * 4)
        self.dec = nn.Sequential(
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())

    def encode(self, x):
        h = self.enc(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h).clamp(-12.0, 6.0)

    def decode(self, z):
        return self.dec(self.fc_dec(z).view(-1, 256, 4, 4))

    @staticmethod
    def sample(mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def forward(self, x):
        mu, logvar = self.encode(x)
        return self.decode(self.sample(mu, logvar)), mu, logvar


def kl_per_dim(mu, logvar):
    """KL(q(z|x) || N(0,1)) for each latent dimension, in nats."""
    return 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)


def vae_loss(recon, x, mu, logvar):
    """Squared error summed over pixels + KL summed over dims, averaged over the batch."""
    mse = (recon - x).pow(2).flatten(1).sum(1).mean()
    kl = kl_per_dim(mu, logvar).sum(1).mean()
    return mse + kl, mse, kl


# ---------------------------------------------------------------- Memory (M)
class Memory(nn.Module):
    """(z_t, a_t, h_{t-1}) -> h_t -> a distribution over z_{t+1}, plus reward and P(off track)."""

    def __init__(self, z=Z, h=H, k=K):
        super().__init__()
        self.z, self.h, self.k = z, h, k
        self.gru = nn.GRU(z + 1, h, batch_first=True)
        self.mdn = nn.Linear(h, 3 * k * z)          # 3 x 5 x 16 = 240 numbers
        self.reward = nn.Linear(h, 1)
        self.term = nn.Linear(h, 1)                 # logit

    def forward(self, z, a, h=None):
        """z (B,T,16), a (B,T) -> mixture, reward (B,T), termination logit (B,T), h.

        h=None means the hidden state starts at zero, as at the start of an episode.
        """
        out, h = self.gru(torch.cat([z, a.unsqueeze(-1)], -1), h)
        return self.mixture(out), self.reward(out).squeeze(-1), self.term(out).squeeze(-1), h

    def mixture(self, out):
        p = self.mdn(out).view(*out.shape[:-1], self.z, self.k, 3)
        logw = F.log_softmax(p[..., 0], -1)
        return logw, p[..., 1], p[..., 2].clamp(-6.0, 3.0)      # log-weight, mean, log-std


def mdn_nll(mix, target):
    """-log p(target) under the mixture, one value per latent dimension."""
    logw, mu, logs = mix
    e = (target.unsqueeze(-1) - mu) * torch.exp(-logs)
    return -torch.logsumexp(logw - logs - 0.5 * (e * e + LOG_2PI), -1)


def mdn_mean(mix):
    logw, mu, _ = mix
    return (logw.exp() * mu).sum(-1)


def mdn_std(mix):
    logw, mu, logs = mix
    w = logw.exp()
    m = (w * mu).sum(-1, keepdim=True)
    return (w * (torch.exp(2 * logs) + (mu - m) ** 2)).sum(-1).sqrt()


def mdn_sample(mix, generator=None):
    """Pick a component by weight, then draw from that Gaussian, for every dimension."""
    logw, mu, logs = mix
    shape = logw.shape[:-1]
    idx = torch.multinomial(logw.exp().reshape(-1, logw.shape[-1]), 1, generator=generator)
    idx = idx.view(*shape, 1)
    m, s = mu.gather(-1, idx).squeeze(-1), logs.gather(-1, idx).squeeze(-1).exp()
    return m + s * torch.randn(shape, generator=generator)


@torch.no_grad()
def imagine(mem, z0, acts, h=None, sample=False, generator=None):
    """Open-loop rollout: ONE starting latent and an action sequence, nothing else.

    z0 (B,16), acts (B,N) -> latents (B,N,16) for steps 1..N, rewards (B,N), P(off) (B,N).
    """
    z, zs, rs, ps = z0, [], [], []
    for t in range(acts.shape[1]):
        mix, r, logit, h = mem(z.unsqueeze(1), acts[:, t:t + 1], h)
        z = (mdn_sample(mix, generator) if sample else mdn_mean(mix)).squeeze(1)
        zs.append(z); rs.append(r[:, 0]); ps.append(torch.sigmoid(logit[:, 0]))
    return torch.stack(zs, 1), torch.stack(rs, 1), torch.stack(ps, 1)


def load_vae(path):
    m = VAE(); m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.eval()


def load_memory(path):
    m = Memory(); m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.eval()
