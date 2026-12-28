"""Train V: a convolutional VAE that squeezes a 64x64x3 frame into 16 numbers.

Run:     python train_vision.py          (after collect.py)
Writes:  checkpoints/vision.pt
Options: WM_VAE_EPOCHS (default 20)

Loss = squared pixel error, summed over the pixels and averaged over the batch,
plus the KL term. The last 10 episodes are never loaded for training.
"""
import math
import os
import time

import numpy as np
import torch

import wm_common as C
from wm_models import VAE, Z, kl_per_dim, vae_loss

EPOCHS = C.env_int("WM_VAE_EPOCHS", 20)
BATCH, LR = 64, 1e-3


def gather(data, ids):
    """Real frames of the given episodes, padding dropped, as one uint8 tensor."""
    return torch.from_numpy(np.concatenate([data.frames[i, : data.lens[i]] for i in ids]))


def batch_to_float(frames, idx):
    return frames[idx].permute(0, 3, 1, 2).float().div_(255.0)


@torch.no_grad()
def report(vae, frames):
    """Reconstruction error (decoding the posterior mean) and per-dimension activity."""
    mus, kls, err = [], [], 0.0
    for i in range(0, len(frames), 256):
        x = batch_to_float(frames, slice(i, i + 256))
        mu, lv = vae.encode(x)
        err += (vae.decode(mu) - x).pow(2).sum().item()
        mus.append(mu); kls.append(kl_per_dim(mu, lv))
    return err / len(frames), torch.cat(mus).var(0), torch.cat(kls).mean(0)


def main():
    torch.manual_seed(0); np.random.seed(0)
    data = C.Data()
    train, held = gather(data, data.train_ids), gather(data, data.eval_ids)
    print("vision: %d training frames, %d held-out frames, %d threads"
          % (len(train), len(held), torch.get_num_threads()), flush=True)

    vae = VAE()
    opt = torch.optim.Adam(vae.parameters(), lr=LR)
    steps = EPOCHS * (len(train) // BATCH)
    # short warm-up, then cosine decay: the schedule is fixed in advance and the
    # last weights are kept, so held-out data plays no part in choosing a model
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200)
        * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))

    t0, curve = time.time(), []
    for ep in range(EPOCHS):
        vae.train(); tot = np.zeros(3); n = 0
        perm = torch.randperm(len(train))
        for i in range(0, len(train) - BATCH + 1, BATCH):
            x = batch_to_float(train, perm[i:i + BATCH])
            recon, mu, lv = vae(x)
            loss, mse, kl = vae_loss(recon, x, mu, lv)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += (loss.item(), mse.item(), kl.item()); n += 1
        curve.append((tot / n).tolist())
        print("epoch %2d/%d  loss %7.2f  pixel %7.2f  KL %6.2f   %5.0fs"
              % (ep + 1, EPOCHS, *curve[-1], time.time() - t0), flush=True)

    vae.eval(); os.makedirs(C.CKPT, exist_ok=True)
    torch.save(vae.state_dict(), C.VAE_PATH)
    secs = time.time() - t0

    tr_mse, var, kl = report(vae, train)
    he_mse, _, _ = report(vae, held)
    # Two yardsticks. KL > 0.1 nats asks "does this dimension carry information?";
    # variance of the posterior mean > 0.01 is the looser one common in papers.
    active, loose = (kl > 0.1).numpy(), (var > 0.01).numpy()
    order = np.argsort(-kl.numpy())
    print("\nreconstruction, squared error summed over 12288 pixel values:")
    print("  training %.2f   held-out %.2f   (held-out per value: %.6f)"
          % (tr_mse, he_mse, he_mse / 12288))
    print("active latent dimensions: %d of %d carry more than 0.1 nats (variance-of-mean > 0.01 would count %d)"
          % (active.sum(), Z, loose.sum()))
    print("  dim   KL (nats)   var of mean")
    for d in order:
        print("  %3d   %8.3f   %10.4f   %s" % (d, kl[d], var[d], "active" if active[d] else "-"))
    print("saved %s after %.1f min of training" % (C.VAE_PATH, secs / 60))
    C.update_metrics("vision", dict(
        epochs=EPOCHS, batch=BATCH, train_minutes=secs / 60, threads=torch.get_num_threads(),
        recon_sse_train=tr_mse, recon_sse_heldout=he_mse, active_dims=int(active.sum()), active_dims_var001=int(loose.sum()),
        active=[int(d) for d in np.where(active)[0]],
        kl_per_dim=kl.tolist(), var_of_mean=var.tolist(), curve=curve,
        parameters=sum(p.numel() for p in vae.parameters())))


if __name__ == "__main__":
    main()
