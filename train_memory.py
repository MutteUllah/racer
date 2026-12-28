"""Train M: a GRU with a mixture density head that predicts the next latent.

Run:     python train_memory.py          (after train_vision.py)
Writes:  checkpoints/memory.pt
Options: WM_MEM_EPOCHS (default 900)

Per step the GRU reads [z_t (16), a_t (1)]. From h_t it predicts
  - a mixture of 5 Gaussians for each of the 16 numbers in z_{t+1}
  - the reward r_t                       (mean squared error)
  - whether the car just left the track  (binary cross-entropy)
Supervised learning on recorded data only. Nothing here is optimised for reward.
"""
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import wm_common as C
from wm_models import VAE, Memory, Z, load_vae, mdn_nll

EPOCHS = C.env_int("WM_MEM_EPOCHS", 900)
BATCH, LR = 16, 2e-2
# The latent term is a sum over 16 dimensions and dominates. Squared reward error
# is below 0.001 and off-track steps are 1 in 400, so unweighted their gradients
# are lost: with small weights the termination head never fired once.
W_REWARD = float(os.environ.get("WM_W_REWARD", 100.0))
W_TERM = float(os.environ.get("WM_W_TERM", 10.0))


@torch.no_grad()
def encode_episodes(vae, data, ids):
    """Posterior mean and log-variance of every real frame, padded to MAX_T."""
    mu = torch.zeros(len(ids), C.MAX_T, Z)
    lv = torch.zeros(len(ids), C.MAX_T, Z)
    for j, ep in enumerate(ids):
        m, l = vae.encode(data.episode_frames(ep))
        mu[j, : len(m)], lv[j, : len(l)] = m, l
    return mu, lv


def make_masks(lens):
    """Two masks, because the last step of an episode is special.

    Its reward and termination flag are recorded, but the frame that follows it
    is not. So step L-1 counts for those two heads and not for the latent.
    """
    t = torch.arange(C.MAX_T).unsqueeze(0)
    L = torch.as_tensor(lens).unsqueeze(1)
    return (t < L).float(), (t < L - 1).float()


def losses(mem, z_in, a, z_next, rew, term, m_step, m_next):
    mix, r, logit, _ = mem(z_in, a)                       # h starts at zero
    # inputs cover t = 0..T-1; the target at t is the latent of frame t+1
    nll = (mdn_nll(mix, z_next).sum(-1) * m_next).sum() / m_next.sum()
    rmse2 = ((r - rew).pow(2) * m_step).sum() / m_step.sum()
    bce = (F.binary_cross_entropy_with_logits(logit, term, reduction="none") * m_step).sum() / m_step.sum()
    return nll, rmse2, bce


def shift(z):
    """Latent of the next frame at every step (the final column is masked out)."""
    return torch.cat([z[:, 1:], torch.zeros_like(z[:, :1])], 1)


def main():
    torch.manual_seed(0); np.random.seed(0)
    data, vae = C.Data(), load_vae(C.VAE_PATH)
    t_enc = time.time()

    def tensors(ids):
        mu, lv = encode_episodes(vae, data, ids)
        return (mu, lv, torch.from_numpy(data.acts[ids]), torch.from_numpy(data.rews[ids]),
                torch.from_numpy(data.crashed[ids].astype(np.float32)), *make_masks(data.lens[ids]))

    mu, lv, a, r, d, m_step, m_next = tensors(data.train_ids)
    held = tensors(data.eval_ids)
    n = len(mu)
    print("memory: %d training episodes, %d steps, %d of them leave the track (encoded in %.0fs)"
          % (n, int(m_step.sum()), int((d * m_step).sum()), time.time() - t_enc), flush=True)

    mem = Memory()
    opt = torch.optim.Adam(mem.parameters(), lr=LR)
    steps = EPOCHS * math.ceil(n / BATCH)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100)
        * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))

    t0, curve = time.time(), []
    for ep in range(EPOCHS):
        z = VAE.sample(mu, lv)                  # fresh posterior sample every epoch
        z_next = shift(z)
        tot = np.zeros(3); k = 0
        for idx in torch.randperm(n).split(BATCH):
            T = int(data.lens[data.train_ids[idx.numpy()]].max())
            b = [v[idx, :T] for v in (z, a, z_next, r, d, m_step, m_next)]
            nll, rm, bce = losses(mem, *b)
            loss = nll + W_REWARD * rm + W_TERM * bce
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(mem.parameters(), 1.0)
            opt.step(); sched.step()
            tot += (nll.item(), rm.item(), bce.item()); k += 1
        curve.append((tot / k).tolist())
        if (ep + 1) % max(1, EPOCHS // 20) == 0:
            print("epoch %4d/%d  latent NLL %8.3f  reward MSE %.5f  termination BCE %.5f   %4.0fs"
                  % (ep + 1, EPOCHS, *curve[-1], time.time() - t0), flush=True)

    mem.eval(); os.makedirs(C.CKPT, exist_ok=True)
    torch.save(mem.state_dict(), C.MEM_PATH)
    secs = time.time() - t0
    with torch.no_grad():
        hmu, hlv, ha, hr, hd, hs, hn = held
        z = VAE.sample(hmu, hlv)
        h_losses = [v.item() for v in losses(mem, z, ha, shift(z), hr, hd, hs, hn)]
    print("\nheld-out: latent NLL %.3f  reward MSE %.5f  termination BCE %.5f" % tuple(h_losses))
    print("saved %s after %.1f min of training" % (C.MEM_PATH, secs / 60))
    C.update_metrics("memory", dict(
        epochs=EPOCHS, batch=BATCH, train_minutes=secs / 60, w_reward=W_REWARD, w_term=W_TERM,
        train_final=curve[-1], heldout=h_losses, curve=curve[::max(1, EPOCHS // 100)],
        parameters=sum(p.numel() for p in mem.parameters())))


if __name__ == "__main__":
    main()
