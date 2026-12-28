"""Shared pieces: paths, the train / held-out split, data loading, reporting.

Nothing in this file or in the training scripts calls the simulator. The only
data source is what collect.py wrote to disk.
"""
import json
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("WM_DATA", os.path.join(HERE, "data"))

# WM_DEV=1 is for tuning only. It trains on episodes 0-99, scores on 100-109 and
# never touches the real held-out episodes. Every setting in this project was
# chosen that way.
DEV = os.environ.get("WM_DEV", "0") == "1"

N_HOLDOUT = 10                      # last 10 episodes: never seen by V or M
MAX_T = 250                         # the environment's time limit

CKPT = os.path.join(HERE, "checkpoints_dev" if DEV else "checkpoints")
FIGS = os.path.join(HERE, "figures_dev" if DEV else "figures")
VAE_PATH = os.path.join(CKPT, "vision.pt")
MEM_PATH = os.path.join(CKPT, "memory.pt")
METRICS = os.path.join(HERE, "metrics_dev.json" if DEV else "metrics.json")


def split(n_episodes):
    """-> (training episode ids, evaluation episode ids)."""
    first_held = n_episodes - N_HOLDOUT
    if DEV:
        return np.arange(first_held - 10), np.arange(first_held - 10, first_held)
    return np.arange(first_held), np.arange(first_held, n_episodes)


class Data:
    """The arrays written by collect.py. Frames stay uint8 and memory-mapped."""

    def __init__(self):
        path = os.path.join(DATA, "frames.npy")
        if not os.path.exists(path):
            raise SystemExit("No dataset at %s\nRun this first:  python collect.py" % path)
        load = lambda n: np.load(os.path.join(DATA, n + ".npy"))
        self.frames = np.load(path, mmap_mode="r")
        self.acts, self.rews = load("acts"), load("rews")
        self.dones, self.lens = load("dones"), load("lens").astype(np.int64)
        self.offs = load("offs")
        self.n = len(self.lens)
        # done=1 is ALSO set when the 250-step clock runs out. That is a
        # property of the episode limit, not of the road, and no frame shows it.
        # The environment gives exactly 0 reward only when the car leaves the
        # track, so that is what separates a real termination from a time-out.
        self.crashed = (self.dones == 1) & (self.rews == 0.0)
        self.train_ids, self.eval_ids = split(self.n)

    def episode_frames(self, ep):
        """All real frames of one episode as a float tensor (T,3,64,64) in [0,1]."""
        return to_tensor(self.frames[ep, : self.lens[ep]])


def to_tensor(frames_uint8):
    """(N,64,64,3) uint8 -> (N,3,64,64) float in [0,1]."""
    x = torch.from_numpy(np.array(frames_uint8, copy=True))
    return x.permute(0, 3, 1, 2).float().div_(255.0)


def to_image(x):
    """(3,64,64) float in [0,1] -> (64,64,3) uint8."""
    x = x.detach().clamp(0, 1).mul(255).round().byte()
    return x.permute(1, 2, 0).contiguous().numpy()


def update_metrics(section, values):
    """Merge one section into metrics.json so the README numbers have a source."""
    allm = {}
    if os.path.exists(METRICS):
        with open(METRICS) as f:
            allm = json.load(f)
    allm[section] = values
    with open(METRICS, "w") as f:
        json.dump(allm, f, indent=2)


def env_int(name, default):
    return int(os.environ.get(name, default))
