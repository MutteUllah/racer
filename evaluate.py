"""Part 1: does the model predict the next state? Held-out episodes only.

Run:     python evaluate.py          (after train_vision.py and train_memory.py)
Writes:  figures/*.png and the "evaluation" section of metrics.json

Two reference points accompany every error figure:
  persistence  "the next state equals the current state"
  VAE floor    encode the real next frame and decode it straight back: the best
               any predictor can do through a 16-number bottleneck
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import wm_common as C
from train_memory import encode_episodes
from wm_models import VAE, Z, imagine, load_memory, load_vae, mdn_mean, mdn_nll, mdn_std

HORIZON = 80
START_EVERY = 5          # spacing of the extra rollouts that start mid-episode
WARMUP = 10              # real frames shown first in the warm-start comparison
CTX = 12                 # longest warm-up tested in the first-prediction study
VIEW_STEPS = 44 * 0.109375 / 0.35     # rows ahead of the car x distance per row / speed

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#c2c2c2", "axes.grid": True,
    "grid.color": "#e7e7e7", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
    "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 2,
    "savefig.dpi": 130, "savefig.bbox": "tight"})


def px(a, b):
    """Mean squared error per pixel value for each image in a batch."""
    return (a - b).pow(2).flatten(1).mean(1)


def is_road(x):
    """Everything that is not grass. Grass is the only colour with green far above red."""
    return (x[:, 1] - x[:, 0]) < 0.16


def road_iou(a, b):
    a, b = is_road(a), is_road(b)
    return (a & b).flatten(1).sum(1).float() / (a | b).flatten(1).sum(1).clamp(min=1).float()


def memoryless_probe(vae, data):
    """Is a bad first prediction the frame's fault or the memory's?

    A small feed-forward net predicts z_{t+1} from (z_t, a_t) alone, with no
    history at all. If one frame lacked information the model needs, this net
    would be bad everywhere. It is a measuring instrument, not part of the model.
    """
    torch.manual_seed(0)
    mu, lv = encode_episodes(vae, data, data.train_ids)
    ok = torch.arange(C.MAX_T)[None] < torch.as_tensor(data.lens[data.train_ids])[:, None] - 1
    a = torch.from_numpy(data.acts[data.train_ids])[ok][:, None]
    nxt = lambda v: torch.cat([v[:, 1:], v[:, :1]], 1)[ok]
    m0, l0, m1, l1 = mu[ok], lv[ok], nxt(mu), nxt(lv)
    net = torch.nn.Sequential(torch.nn.Linear(Z + 1, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256),
                              torch.nn.SiLU(), torch.nn.Linear(256, Z))
    steps = 6000
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    with torch.enable_grad():
        for _ in range(steps):
            i = torch.randint(len(a), (512,))
            z = VAE.sample(m0[i], l0[i])
            loss = (z + net(torch.cat([z, a[i]], 1)) - VAE.sample(m1[i], l1[i])).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return lambda z, a: z + net(torch.cat([z, a[:, None]], 1))


def save(fig, name):
    os.makedirs(C.FIGS, exist_ok=True)
    fig.savefig(os.path.join(C.FIGS, name)); plt.close(fig)
    print("  wrote", os.path.join(os.path.basename(C.FIGS), name))


def strip(fig, axes, row, label):
    axes[row, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=10, color=INK)


def image_grid(rows, cols, w=1.25):
    fig, ax = plt.subplots(rows, cols, figsize=(cols * w + 1.4, rows * w + 0.5), squeeze=False)
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for s in a.spines.values(): s.set_visible(False)
    fig.subplots_adjust(wspace=0.06, hspace=0.08)
    return fig, ax


def imshow(ax, x):
    ax.imshow(x.clamp(0, 1).permute(1, 2, 0).numpy(), interpolation="nearest")


@torch.no_grad()
def main():
    torch.manual_seed(0)
    data, vae, mem = C.Data(), load_vae(C.VAE_PATH), load_memory(C.MEM_PATH)
    out = {"episodes": [int(e) for e in data.eval_ids]}
    eps = []
    for e in data.eval_ids:                       # everything needed, per held-out episode
        L = int(data.lens[e]); x = data.episode_frames(e); mu, lv = vae.encode(x)
        eps.append(dict(id=int(e), L=L, x=x, mu=mu, lv=lv, rec=vae.decode(mu),
                        a=torch.from_numpy(data.acts[e, :L].copy()),
                        r=torch.from_numpy(data.rews[e, :L].copy()),
                        d=torch.from_numpy(data.crashed[e, :L].copy())))
    active = torch.tensor(C.json.load(open(C.METRICS))["vision"]["active"])

    # ============================================ 1. one step, teacher forced
    S = {k: [] for k in ("lat", "lat_p", "lat_a", "lat_pa", "pix", "pix_p", "pix_pv", "floor",
                         "nll", "std", "err", "t")}
    rp, rt, rprev, pt, dt = [], [], [], [], []
    for ep in eps:
        mix, r, logit, _ = mem(ep["mu"][None], ep["a"][None])
        pred = mdn_mean(mix)[0]
        ep["pred"], ep["pred_img"] = pred, vae.decode(pred[:-1])
        z0, z1, x0, x1 = ep["mu"][:-1], ep["mu"][1:], ep["x"][:-1], ep["x"][1:]
        e2, p2 = (pred[:-1] - z1) ** 2, (z0 - z1) ** 2
        S["lat"].append(e2.mean(1)); S["lat_p"].append(p2.mean(1))
        S["lat_a"].append(e2[:, active].mean(1)); S["lat_pa"].append(p2[:, active].mean(1))
        S["pix"].append(px(ep["pred_img"], x1)); S["pix_p"].append(px(x0, x1))
        S["pix_pv"].append(px(ep["rec"][:-1], x1)); S["floor"].append(px(ep["rec"][1:], x1))
        S["nll"].append(mdn_nll(tuple(m[:, :-1] for m in mix), z1[None])[0].sum(1))
        # the mixture was trained to predict SAMPLED latents, so its spread is
        # checked against samples (everything else uses the posterior mean)
        zs_in, zs_out = VAE.sample(ep["mu"], ep["lv"]), VAE.sample(ep["mu"], ep["lv"])
        ms, _, _, _ = mem(zs_in[None], ep["a"][None])
        S["std"].append(mdn_std(ms)[0, :-1][:, active])
        S["err"].append((mdn_mean(ms)[0, :-1] - zs_out[1:])[:, active])
        S["t"].append(torch.arange(ep["L"] - 1))
        ep["r_hat"], ep["p_off"] = r[0], torch.sigmoid(logit[0])
        rp.append(r[0]); rt.append(ep["r"]); pt.append(ep["p_off"]); dt.append(ep["d"])
        rprev.append(torch.cat([ep["r"][:1] * float("nan"), ep["r"][:-1]]))
    S = {k: torch.cat(v) for k, v in S.items()}
    m = lambda k: S[k].mean().item()
    one = dict(n=len(S["t"]), latent_mse=m("lat"), latent_mse_persistence=m("lat_p"),
               latent_mse_active=m("lat_a"), latent_mse_persistence_active=m("lat_pa"),
               pixel_mse=m("pix"), pixel_mse_persistence_raw=m("pix_p"),
               pixel_mse_persistence_vae=m("pix_pv"), pixel_mse_floor=m("floor"), nll=m("nll"),
               median_pixel=S["pix"].median().item(), median_floor=S["floor"].median().item(),
               z_rms=(S["err"] / S["std"]).pow(2).mean().sqrt().item(),
               within_1sd=((S["err"].abs() < S["std"]).float().mean()).item())
    one["latent_ratio"] = one["latent_mse_persistence"] / one["latent_mse"]
    one["pixel_gap_closed"] = ((one["pixel_mse_persistence_vae"] - one["pixel_mse"])
                               / (one["pixel_mse_persistence_vae"] - one["pixel_mse_floor"]))
    out["one_step"] = one
    print("\n1. ONE STEP, TEACHER FORCED (%d predictions, 10 held-out episodes)" % one["n"])
    print("                         latent MSE    active dims    pixel MSE")
    print("  persistence            %10.4f   %10.4f   %10.5f  (raw frame: %.5f)" % (
        one["latent_mse_persistence"], one["latent_mse_persistence_active"],
        one["pixel_mse_persistence_vae"], one["pixel_mse_persistence_raw"]))
    print("  world model            %10.4f   %10.4f   %10.5f" % (
        one["latent_mse"], one["latent_mse_active"], one["pixel_mse"]))
    print("  VAE floor                       -            -   %10.5f" % one["pixel_mse_floor"])
    print("  latent error is %.1fx below persistence; %.0f%% of the pixel gap to the floor closed"
          % (one["latent_ratio"], 100 * one["pixel_gap_closed"]))
    print("  uncertainty: actual error / predicted std = %.2f rms, %.0f%% within 1 std (Gaussian: 68%%)"
          % (one["z_rms"], 100 * one["within_1sd"]))

    # ------------------------------------------------- reward and termination
    rp, rt, rprev, pt, dt = map(torch.cat, (rp, rt, rprev, pt, dt))
    train_mean = float(np.mean(np.concatenate([data.rews[i, :data.lens[i]] for i in data.train_ids])))
    ok = ~torch.isnan(rprev); edge = rt < 0.5
    rew = dict(n=len(rt), mse=(rp - rt).pow(2).mean().item(), mae=(rp - rt).abs().mean().item(),
               mse_mean=(rt - train_mean).pow(2).mean().item(),
               mse_prev=(rprev[ok] - rt[ok]).pow(2).mean().item(),
               mae_low=(rp - rt).abs()[edge].mean().item(), n_low=int(edge.sum()),
               bias_low=(rp - rt)[edge].mean().item(), mae_high=(rp - rt).abs()[~edge].mean().item())
    rew["r2"] = 1 - rew["mse"] / rt.var(unbiased=False).item()
    fire = pt > 0.5
    term = dict(events=int(dt.sum()), caught=int((fire & dt).sum()), false_alarms=int((fire & ~dt).sum()),
                p_at_events=[round(v, 3) for v in pt[dt].tolist()], steps=len(dt),
                p_elsewhere_mean=pt[~dt].mean().item(),
                auc=(pt[dt][:, None] > pt[~dt][None]).float().mean().item())
    # a false alarm one or two steps early is a near miss, not nonsense
    near = 0
    for ep in eps:
        for t in torch.where((ep["p_off"] > 0.5) & ~ep["d"])[0].tolist():
            near += bool(ep["d"].any()) and ep["L"] - 1 - t <= 3
    term["false_alarms_within_3_steps_of_exit"] = int(near)
    out["reward"], out["termination"] = rew, term
    print("\n2. REWARD HEAD   MSE %.5f  MAE %.4f  R2 %.3f" % (rew["mse"], rew["mae"], rew["r2"]))
    print("   baselines: training mean %.5f, previous reward %.5f" % (rew["mse_mean"], rew["mse_prev"]))
    print("   near the edge (reward < 0.5, %d steps): MAE %.3f, bias %+.3f; elsewhere MAE %.3f"
          % (rew["n_low"], rew["mae_low"], rew["bias_low"], rew["mae_high"]))
    print("   TERMINATION: caught %d of %d exits at p > 0.5, %d false alarms in %d steps (%d of them within 3 steps of a real exit)"
          % (term["caught"], term["events"], term["false_alarms"], term["steps"] - term["events"], near))
    print("   p at the true exits:", term["p_at_events"], "  AUC %.4f" % term["auc"])

    # =============================== 3. the first prediction, measured directly
    t = S["t"]
    first = dict(n_first=int((t == 0).sum()), latent_t0=S["lat"][t == 0].mean().item(),
                 latent_later=S["lat"][t >= CTX].mean().item(),
                 latent_later_median=S["lat"][t >= CTX].median().item(),
                 latent_t0_median=S["lat"][t == 0].median().item(),
                 pixel_t0=S["pix"][t == 0].mean().item(), pixel_later=S["pix"][t >= CTX].mean().item(),
                 floor_t0=S["floor"][t == 0].mean().item(), floor_later=S["floor"][t >= CTX].mean().item(),
                 by_step=[S["lat"][t == k].mean().item() for k in range(CTX + 1)])
    # Only 10 episodes have a first step, and starts are not typical states. So
    # also score the SAME targets with h reset to zero k steps earlier: any
    # difference between columns is then due to memory alone.
    lat_k, pix_k = [], []
    for k in range(CTX + 1):
        l, q = [], []
        for ep in eps:
            idx = torch.arange(CTX, ep["L"] - 1)
            if len(idx) == 0: continue
            win = torch.stack([idx - k + j for j in range(k + 1)], 1)
            mix, _, _, _ = mem(ep["mu"][win], ep["a"][win])
            p = mdn_mean(mix)[:, -1]
            l.append((p - ep["mu"][idx + 1]).pow(2).mean(1)); q.append(px(vae.decode(p), ep["x"][idx + 1]))
        lat_k.append(torch.cat(l)); pix_k.append(torch.cat(q))
    warm = S["lat"][t >= CTX]
    probe = memoryless_probe(vae, data)
    pe = torch.cat([(probe(ep["mu"][:-1], ep["a"][:-1]) - ep["mu"][1:]).pow(2).mean(1) for ep in eps])
    first.update(context_latent=[v.mean().item() for v in lat_k], context_pixel=[v.mean().item() for v in pix_k],
                 n_context=len(lat_k[0]), full_history=warm.mean().item(),
                 cold_over_warm=lat_k[0].mean().item() / warm.mean().item(),
                 cold_worse_fraction=(lat_k[0] > warm).float().mean().item(),
                 persistence=S["lat_p"][t >= CTX].mean().item(),
                 persistence_t0=S["lat_p"][t == 0].mean().item(),
                 probe_t0=pe[t == 0].mean().item(), probe_later=pe[t >= CTX].mean().item())
    out["first_step"] = first
    print("\n3. THE FIRST PREDICTION (h = 0)")
    print("   real episode starts: latent MSE %.4f at t=0 (n=%d) vs %.4f at t>=%d   ratio %.2f"
          % (first["latent_t0"], first["n_first"], first["latent_later"], CTX, first["latent_t0"] / first["latent_later"]))
    print("   pixel MSE            %.5f at t=0 (floor %.5f) vs %.5f later (floor %.5f)"
          % (first["pixel_t0"], first["floor_t0"], first["pixel_later"], first["floor_later"]))
    print("   same %d targets, h reset k steps earlier:" % first["n_context"],
          " ".join("%d:%.4f" % (k, v) for k, v in enumerate(first["context_latent"])))
    print("   full history: %.4f   cold / warm = %.2fx" % (first["full_history"], first["cold_over_warm"]))
    print("   memoryless probe, single frame + action only: %.4f at t=0, %.4f at t>=%d"
          % (first["probe_t0"], first["probe_later"], CTX))
    print("   persistence: %.4f at t=0, %.4f at t>=%d" % (first["persistence_t0"], first["persistence"], CTX))

    # ================================================ 4. open-loop imagination
    # Headline: start at the first frame of an episode, exactly how the model was
    # trained and how the viewer is used. One rollout per long-enough episode.
    used = [j for j, ep in enumerate(eps) if ep["L"] > HORIZON]
    gen = np.random.default_rng(0)

    def rollouts(starts, warmup=0, sample=False):
        """-> dict of (n, HORIZON) error arrays for rollouts starting at (episode, step)."""
        z0 = torch.stack([eps[j]["mu"][s] for j, s in starts])
        acts = torch.stack([eps[j]["a"][s:s + HORIZON] for j, s in starts])
        tz = torch.stack([eps[j]["mu"][s + 1:s + HORIZON + 1] for j, s in starts])
        tr = torch.stack([eps[j]["r"][s:s + HORIZON] for j, s in starts])
        h = None
        if warmup:
            _, _, _, h = mem(torch.stack([eps[j]["mu"][s - warmup:s] for j, s in starts]),
                             torch.stack([eps[j]["a"][s - warmup:s] for j, s in starts]))
        zi, ri, pi = imagine(mem, z0, acts, h, sample, torch.Generator().manual_seed(0))
        E = {k: [] for k in ("model", "frozen", "floor", "chance", "iou", "iou_frozen", "iou_floor", "iou_chance")}
        for n, (j, s) in enumerate(starts):
            ep = eps[j]; real = ep["x"][s + 1:s + HORIZON + 1]
            pick = [eps[q] for q in gen.choice([q for q in range(len(eps)) if q != j], HORIZON)]
            guess = dict(model=vae.decode(zi[n]), floor=ep["rec"][s + 1:s + HORIZON + 1],
                         frozen=ep["rec"][s:s + 1].expand(HORIZON, -1, -1, -1),
                         # a real frame from a DIFFERENT episode: what "no idea" costs
                         chance=torch.stack([q["rec"][gen.integers(q["L"])] for q in pick]))
            for k, v in guess.items():
                E[k].append(px(v, real)); E["iou" if k == "model" else "iou_" + k].append(road_iou(v, real))
        E = {k: torch.stack(v).numpy() for k, v in E.items()}
        E["latent"] = (zi - tz).pow(2).mean(-1).numpy()
        E["latent_frozen"] = (z0[:, None] - tz).pow(2).mean(-1).numpy()
        E["reward_mae"], E["reward_mae_mean"] = (ri - tr).abs().numpy(), (tr - train_mean).abs().numpy()
        E["p_off"] = pi.numpy()
        return E

    def by_episode(E, starts):
        """Average inside each episode first, so long episodes do not dominate."""
        who = np.array([j for j, _ in starts])
        return {k: np.stack([v[who == j].mean(0) for j in sorted(set(who))]) for k, v in E.items()}

    starts0 = [(j, 0) for j in used]
    M = rollouts(starts0)
    mean = {k: v.mean(0) for k, v in M.items()}
    sampled = rollouts(starts0, sample=True)["model"].mean(0)
    mids = [(j, s) for j in used for s in range(WARMUP, eps[j]["L"] - HORIZON, START_EVERY)]
    cold = {k: v.mean(0) for k, v in by_episode(rollouts(mids), mids).items()}
    warmed = {k: v.mean(0) for k, v in by_episode(rollouts(mids, WARMUP), mids).items()}

    chance_lvl, floor_lvl = mean["chance"].mean(), mean["floor"].mean()
    half = 0.5 * (chance_lvl + floor_lvl)
    def first_above(curve, level):
        hit = np.where(curve > level)[0]
        return int(hit[0]) + 1 if len(hit) else None
    trust = first_above(mean["model"], half)
    per_ep = [first_above(v, half) for v in M["model"]]
    # The mean hides a wide spread between episodes, so the figure to trust is the
    # MEDIAN episode's crossing (never crossing counts as HORIZON + 1).
    trust_median = float(np.median([v or HORIZON + 1 for v in per_ep]))
    pts = [1, 5, 10, 15, 20, 25, 30, 40, 60, 80]
    op = dict(rollouts=len(starts0), episodes_used=[eps[j]["id"] for j in used], horizon=HORIZON,
              chance=float(chance_lvl), floor=float(floor_lvl), halfway=float(half),
              halfway_step=trust, halfway_step_per_episode=per_ep,
              halfway_step_median_episode=trust_median, view_steps=VIEW_STEPS,
              iou_chance=float(mean["iou_chance"].mean()),
              iou_below_080=first_above(-mean["iou"], -0.80),
              frozen_halfway_step=first_above(mean["frozen"], half),
              worse_than_unrelated_step=first_above(mean["model"], chance_lvl),
              halfway_step_mid_episode_cold=first_above(cold["model"], half),
              halfway_step_mid_episode_warm=first_above(warmed["model"], half), mid_rollouts=len(mids),
              false_exits=int((M["p_off"] > 0.5).any(1).sum()),
              false_exit_steps=[int(np.argmax(p > 0.5)) + 1 if (p > 0.5).any() else None for p in M["p_off"]],
              at={str(k): {**{n: float(v[k - 1]) for n, v in mean.items()}, "sampled": float(sampled[k - 1]),
                           "mid_cold": float(cold["model"][k - 1]), "mid_warm": float(warmed["model"][k - 1])}
                  for k in pts})
    out["open_loop"] = op
    print("\n4. OPEN LOOP: one real frame (t=0), then %d steps on its own predictions, %d episodes" % (HORIZON, len(used)))
    print("                 ---- pixel MSE ----------------   -- road overlap --   reward   | mid-episode starts, pixel MSE")
    print("   step   model  sampled  frozen   floor      model  frozen        MAE   |   cold h=0   after %d real frames" % WARMUP)
    for k in pts:
        v = op["at"][str(k)]
        print("   %4d  %.4f  %.4f  %.4f  %.4f      %.2f   %.2f         %.3f   |   %.4f     %.4f" % (
            k, v["model"], v["sampled"], v["frozen"], v["floor"], v["iou"], v["iou_frozen"],
            v["reward_mae"], v["mid_cold"], v["mid_warm"]))
    print("   unrelated real frame: %.4f, overlap %.2f" % (chance_lvl, op["iou_chance"]))
    print("   halfway from floor to unrelated (%.4f) is crossed at step %s by the mean curve, %.0f in the median episode"
          % (half, trust, trust_median))
    print("   per episode: %s   frozen first frame: step %s" % (per_ep, op["frozen_halfway_step"]))
    print("   mid-episode starts cross it at step %s cold, %s warmed up"
          % (op["halfway_step_mid_episode_cold"], op["halfway_step_mid_episode_warm"]))
    print("   all road the car reaches after step %.0f was outside the first frame" % VIEW_STEPS)
    print("   the model declared an exit in %d of %d rollouts, first at steps %s; reality had none"
          % (op["false_exits"], len(starts0), op["false_exit_steps"]))

    # ==================================== 5. does the dream obey the steering?
    # Hold one constant action from the first frame of each held-out track and
    # compare when the real car leaves the road with when the dream says it does.
    # The simulator is only the reference here; the model never sees its output.
    os.environ.setdefault("WM_QUIET", "1")
    from env import RaceEnv
    print("\n5. HOLDING ONE STEERING VALUE on the 10 held-out tracks (step at which the car leaves the road)")
    seeds = [5000 + int(e) - data.n // 2 for e in data.eval_ids]     # as in collect.py
    steer, missed = {}, []
    for name, act in (("full left", 1.0), ("straight", 0.0), ("full right", -1.0)):
        real_exit, dream_exit, ious = [], [], []
        for ep, seed in zip(eps, seeds):
            sim = RaceEnv(); first_frame = sim.reset(seed=seed)
            assert np.array_equal(first_frame, data.frames[ep["id"], 0])      # same track as recorded
            frames, done = [], False
            while not done and len(frames) < HORIZON:
                f, rew_, done = sim.step(act); frames.append(f)
            real_exit.append(len(frames) if done else None)
            z, _, p = imagine(mem, ep["mu"][:1], torch.full((1, HORIZON), act))
            p = p[0].numpy(); dream_exit.append(int(np.argmax(p > 0.5)) + 1 if (p > 0.5).any() else None)
            if done and dream_exit[-1] is None: missed.append((ep, act, frames, z[0]))
            ious.append(road_iou(vae.decode(z[0, :len(frames)]), C.to_tensor(np.stack(frames))).mean().item())
        gap = [abs(a - b) for a, b in zip(real_exit, dream_exit) if a and b]
        steer[name] = dict(action=act, real_exit=real_exit, dream_exit=dream_exit,
                           both=len(gap), median_gap=float(np.median(gap)) if gap else None,
                           mean_iou_until_exit=float(np.mean(ious)))
        print("   %-10s  real  %s\n               dream %s   road overlap until exit %.2f"
              % (name, real_exit, dream_exit, np.mean(ious)))
    out["constant_steering"] = steer

    # ================================================================ figures
    print("\nfigures")
    # --- 1: one-step. Column 1 is an episode's first prediction; the rest are evenly spaced.
    cols = [(0, 0)] + [(j, int(f * (eps[j]["L"] - 2))) for j, f in
                       zip((0, 2, 3, 4, 6, 8, 9), (0.5, 0.3, 0.6, 0.8, 0.5, 0.7, 0.4))]
    fig, ax = image_grid(4, len(cols))
    for c, (j, s) in enumerate(cols):
        ep = eps[j]; pred, act = ep["pred_img"][s], ep["x"][s + 1]
        for r_, im in enumerate((ep["x"][s], pred, act, (pred - act).abs() * 4)):
            imshow(ax[r_, c], im)
        ax[0, c].set_title("ep %d, t=%d\nsteer %+.2f" % (ep["id"], s, ep["a"][s]), fontsize=8, loc="center")
    for r_, l in enumerate(("current frame", "predicted next", "actual next", "difference x4")):
        strip(fig, ax, r_, l)
    save(fig, "1_one_step.png")

    # --- 2: open loop from t = 0 of the first three long-enough episodes (not picked by quality)
    hs = [0, 1, 5, 10, 15, 20, 30, 40, 60, 80]
    show = used[:3]
    fig, ax = image_grid(2 * len(show), len(hs), 1.2)
    for i, j in enumerate(show):
        ep = eps[j]
        z, _, p = imagine(mem, ep["mu"][:1], ep["a"][None, :HORIZON])
        dream = vae.decode(z[0])
        for c, h in enumerate(hs):
            imshow(ax[2 * i, c], ep["x"][h])
            imshow(ax[2 * i + 1, c], ep["rec"][0] if h == 0 else dream[h - 1])
            if i == 0: ax[0, c].set_title("given" if h == 0 else "step %d" % h, fontsize=9, loc="center")
        strip(fig, ax, 2 * i, "ep %d  reality" % ep["id"]); strip(fig, ax, 2 * i + 1, "imagination")
    save(fig, "2_open_loop.png")

    # --- 3: error vs horizon
    x = np.arange(1, HORIZON + 1)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    def line(a, y, c, lab, **k): a.plot(x, y, color=c, label=lab, **k)
    for r_ in M["model"]: ax[0].plot(x, r_, color=BLUE, alpha=0.18, lw=1)
    line(ax[0], mean["model"], BLUE, "world model"); line(ax[0], mean["frozen"], ORANGE, "frozen first frame")
    line(ax[0], mean["floor"], AQUA, "VAE floor")
    ax[0].axhline(chance_lvl, color=GREY, ls="--", lw=1.5, label="unrelated real frame")
    if trust:
        ax[0].plot([trust], [mean["model"][trust - 1]], "o", ms=8, color=BLUE, mec="white", mew=2)
        ax[0].annotate("mean curve is halfway\nto unrelated: step %d" % trust, (trust, mean["model"][trust - 1]),
                       xytext=(14, -40), textcoords="offset points", fontsize=9, color=INK)
    ax[0].set_title("Pixel error (thin lines: single episodes)"); ax[0].set_ylabel("MSE per pixel value")
    line(ax[1], mean["iou"], BLUE, "world model"); line(ax[1], mean["iou_frozen"], ORANGE, "frozen first frame")
    line(ax[1], mean["iou_floor"], AQUA, "VAE floor")
    ax[1].axhline(mean["iou_chance"].mean(), color=GREY, ls="--", lw=1.5, label="unrelated real frame")
    ax[1].set_title("Overlap of imagined and real road"); ax[1].set_ylabel("intersection over union")
    ax[1].set_ylim(0, 1.02)
    line(ax[2], mean["reward_mae"], BLUE, "world model")
    line(ax[2], mean["reward_mae_mean"], GREY, "always guess the mean", ls="--")
    ax[2].set_title("Imagined reward"); ax[2].set_ylabel("mean absolute error")
    for a in ax:
        a.set_xlabel("imagined steps since the last real frame"); a.set_xlim(0, HORIZON)
        if a is not ax[1]: a.set_ylim(0, a.get_ylim()[1] * 1.15)
        a.legend(fontsize=9, loc="lower left" if a is ax[1] else "upper left", ncol=2 if a is ax[0] else 1)
    ax[0].set_ylim(0, 0.075)
    fig.tight_layout(); save(fig, "3_error_vs_horizon.png")

    # --- 4: the first prediction
    fig, ax = plt.subplots(figsize=(6.6, 4))
    ax.plot(range(CTX + 1), first["context_latent"], "-o", color=BLUE, ms=6, mec="white", mew=1.2,
            label="world model")
    ax.axhline(first["full_history"], color=GREY, ls="--", lw=1.5, label="same model with the full history", zorder=3)
    ax.axhline(first["probe_later"], color=ORANGE, lw=1.5, label="memoryless probe: one frame + action only")
    ax.set_xlabel("real steps seen before the one being predicted from (0 = cold start)")
    ax.set_ylabel("one-step latent MSE"); ax.set_ylim(0); ax.legend()
    ax.set_title("Cost of starting with an empty memory (same %d targets)" % first["n_context"])
    save(fig, "4_first_prediction.png")

    # --- 5: what the VAE keeps
    vis = C.json.load(open(C.METRICS))["vision"]
    fig = plt.figure(figsize=(13, 3)); gs = fig.add_gridspec(2, 13, wspace=0.08, hspace=0.08)
    for c in range(7):
        ep = eps[(c * 3) % 10]; s = (c * 7) % ep["L"]
        for r_, im in enumerate((ep["x"][s], ep["rec"][s])):
            a = fig.add_subplot(gs[r_, c]); imshow(a, im); a.set_xticks([]); a.set_yticks([]); a.grid(False)
            for sp in a.spines.values(): sp.set_visible(False)
            if c == 0: a.set_ylabel(("real", "rebuilt")[r_], rotation=0, ha="right", va="center", color=INK)
    a = fig.add_subplot(gs[:, 8:]); order = np.argsort(-np.array(vis["kl_per_dim"]))
    a.bar(range(Z), np.array(vis["kl_per_dim"])[order], color=BLUE, width=0.7); a.grid(axis="x", visible=False)
    a.set_xticks(range(Z)); a.set_xticklabels(order); a.set_xlabel("latent dimension")
    a.set_ylabel("KL (nats)"); a.set_title("Information per dimension: %d of %d active" % (vis["active_dims"], Z))
    save(fig, "5_vision.png")
    # --- 6: the dreams that failed to notice leaving the road (first three, if any)
    if missed:
        hs = [0, 3, 6, 9, 12, 15, 20, 25, 30]
        fig, ax = image_grid(2 * len(missed[:3]), len(hs), 1.2)
        fig.subplots_adjust(hspace=0.22)
        for i, (ep, act, frames, z) in enumerate(missed[:3]):
            sim = RaceEnv(); sim.reset(seed=5000 + ep["id"] - data.n // 2)
            real = [ep["x"][0]] + [C.to_tensor(sim.step(act)[0][None])[0] for _ in range(hs[-1])]
            dream = torch.cat([ep["rec"][:1], vae.decode(z[:hs[-1]])])
            for c, h in enumerate(hs):
                imshow(ax[2 * i, c], real[h]); imshow(ax[2 * i + 1, c], dream[h])
                left = " (off)" if h >= len(frames) else ""
                ax[2 * i, c].set_title("given" if h == 0 else "step %d%s" % (h, left), fontsize=8, loc="center")
            strip(fig, ax, 2 * i, "ep %d  reality" % ep["id"])
            strip(fig, ax, 2 * i + 1, "steer %+.0f  dream" % act)
        save(fig, "6_failure_off_road.png")
    C.update_metrics("evaluation", out)
    print("wrote", os.path.basename(C.METRICS))


if __name__ == "__main__":
    main()
