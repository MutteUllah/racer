"""Part 2: steer the dream.

Run:   python viewer.py          (needs checkpoints/, not data/)

The simulator renders ONE frame and is then discarded. From there every picture
is the world model's own prediction, fed back in as its next input:

    (z, action, h) -> memory model -> next z -> VAE decoder -> screen
                          ^                |
                          +----------------+

Keys   Left / Right  steer          R      new real frame, start again
       M             mean / sample  Space  pause
       + / -         speed          Esc    quit
"""
import json
import os
import random
import tkinter as tk

import torch

import wm_common as C
from wm_models import load_memory, load_vae, mdn_mean, mdn_sample

SCALE = 8                      # 64 px -> 512 px on screen
STEER_MAX, STEER_RATE = 1.0, 0.25    # keys ramp the steering instead of slamming it
BG, PANEL, INK, DIM = "#14161a", "#1d2026", "#f2f2f2", "#9aa0aa"
RED, BLUE, AMBER, GREEN = "#dc3c3d", "#338ced", "#fbb315", "#0aac23"


def one_real_frame():
    """The only place the simulator is used: reset, take one frame, throw it away.

    env.step() is never called anywhere in this file.
    """
    os.environ.setdefault("WM_QUIET", "1")
    from env import RaceEnv
    seed = random.randrange(100_000, 1_000_000)      # far from the training seeds
    sim = RaceEnv()
    frame = sim.reset(seed=seed)
    del sim
    return frame


class Dream:
    """The world model running on its own output. No window, no simulator."""

    def __init__(self):
        for p in (C.VAE_PATH, C.MEM_PATH):
            if not os.path.exists(p):
                raise SystemExit("Missing %s - run train_vision.py and train_memory.py first." % p)
        self.vae, self.mem = load_vae(C.VAE_PATH), load_memory(C.MEM_PATH)
        self.sampling = False

    @torch.no_grad()
    def reset(self, frame):
        self.z = self.vae.encode(C.to_tensor(frame[None]))[0]     # posterior mean
        self.h, self.step_count = None, 0
        self.reward = self.p_off = None

    @torch.no_grad()
    def step(self, action):
        mix, r, logit, self.h = self.mem(self.z.unsqueeze(1), torch.tensor([[float(action)]]), self.h)
        self.z = (mdn_sample(mix) if self.sampling else mdn_mean(mix)).squeeze(1)
        self.reward, self.p_off = r.item(), torch.sigmoid(logit).item()
        self.step_count += 1

    @torch.no_grad()
    def image(self):
        return C.to_image(self.vae.decode(self.z)[0])


class Viewer:
    def __init__(self, root):
        self.root, self.dream = root, Dream()
        self.held, self.release_job = set(), {}
        self.action, self.delay, self.paused = 0.0, 100, False
        self.trust = None
        if os.path.exists(C.METRICS):
            with open(C.METRICS) as f:
                self.trust = json.load(f).get("evaluation", {}).get("open_loop", {}).get("halfway_step_median_episode")

        root.title("World model dream - no simulator running"); root.configure(bg=BG); root.resizable(False, False)
        tk.Label(root, text="SIMULATOR OFF  -  every frame below is predicted by the world model",
                 bg=RED, fg="white", font=("Segoe UI", 13, "bold"), pady=8).grid(row=0, column=0, columnspan=2, sticky="ew")
        self.screen = tk.Label(root, bg=BG, bd=0); self.screen.grid(row=1, column=0, padx=14, pady=14)
        side = tk.Frame(root, bg=BG); side.grid(row=1, column=1, sticky="n", padx=(0, 14), pady=14)

        self.vals = {}
        for key, name in (("step", "Imagined steps"), ("action", "Steering action"),
                          ("reward", "Predicted reward"), ("off", "Predicted P(off track)"), ("mode", "Next latent is")):
            box = tk.Frame(side, bg=PANEL, padx=12, pady=6); box.pack(fill="x", pady=(0, 6))
            tk.Label(box, text=name, bg=PANEL, fg=DIM, font=("Segoe UI", 9), anchor="w").pack(fill="x")
            self.vals[key] = tk.Label(box, bg=PANEL, fg=INK, font=("Consolas", 16, "bold"), anchor="w", width=19)
            self.vals[key].pack(fill="x")
            if key == "action":
                self.bar = tk.Canvas(box, height=8, width=230, bg="#2b2f37", highlightthickness=0); self.bar.pack()

        box = tk.Frame(side, bg=PANEL, padx=12, pady=6); box.pack(fill="x")
        tk.Label(box, text="The only real frame used", bg=PANEL, fg=DIM, font=("Segoe UI", 9), anchor="w").pack(fill="x")
        self.thumb = tk.Label(box, bg=PANEL, bd=0); self.thumb.pack(anchor="w", pady=2)

        self.status = tk.Label(root, bg=BG, fg=INK, font=("Segoe UI", 11, "bold"), anchor="w")
        self.status.grid(row=2, column=0, columnspan=2, sticky="ew", padx=14)
        tk.Label(root, text="Left / Right  steer     R  new real frame     M  mean / sample     "
                 "Space  pause     + / -  speed     Esc  quit",
                 bg=BG, fg=DIM, font=("Segoe UI", 9), anchor="w").grid(row=3, column=0, columnspan=2, sticky="ew", padx=14, pady=(2, 10))

        for k in ("Left", "Right"):
            root.bind("<KeyPress-%s>" % k, lambda e, k=k: self.press(k))
            root.bind("<KeyRelease-%s>" % k, lambda e, k=k: self.release(k))
        root.bind("<FocusOut>", lambda e: self.held.clear())
        root.bind("<Key>", self.other_key)
        root.focus_force()
        self.reset(); root.after(self.delay, self.tick)

    # -- input. Holding a key makes some systems send release/press pairs, so a
    #    release only counts if no new press follows within 30 ms.
    def press(self, k):
        job = self.release_job.pop(k, None)
        if job: self.root.after_cancel(job)
        self.held.add(k)

    def release(self, k):
        self.release_job[k] = self.root.after(30, lambda: (self.held.discard(k), self.release_job.pop(k, None)))

    def other_key(self, e):
        c = (e.char or "").lower()
        if c == "r": self.reset()
        elif c == "m": self.dream.sampling = not self.dream.sampling; self.show()
        elif c == " ": self.paused = not self.paused; self.show()
        elif c in ("+", "="): self.delay = max(30, int(self.delay / 1.25))
        elif c == "-": self.delay = min(500, int(self.delay * 1.25))
        elif e.keysym == "Escape": self.root.destroy()

    # -- the loop
    def reset(self):
        frame = one_real_frame()
        self.dream.reset(frame); self.action = 0.0
        self.thumb_img = self.photo(frame, 2); self.thumb.configure(image=self.thumb_img)
        self.show()

    def tick(self):
        if not self.paused:
            # In this environment POSITIVE steering turns the car left.
            want = STEER_MAX * (("Left" in self.held) - ("Right" in self.held))
            self.action += max(-STEER_RATE, min(STEER_RATE, want - self.action))
            self.dream.step(self.action)
            self.show()
        self.root.after(self.delay, self.tick)

    # -- drawing
    @staticmethod
    def photo(img, scale):
        h, w, _ = img.shape
        big = img.repeat(scale, 0).repeat(scale, 1)
        return tk.PhotoImage(data=b"P6 %d %d 255\n" % (w * scale, h * scale) + big.tobytes(), format="PPM")

    def show(self):
        d = self.dream
        self.img = self.photo(d.image(), SCALE); self.screen.configure(image=self.img)
        side = "left" if self.action > 0.01 else "right" if self.action < -0.01 else "straight"
        self.vals["step"].configure(text=str(d.step_count))
        self.vals["action"].configure(text="%+.2f  %s" % (self.action, side))
        self.vals["reward"].configure(text="-" if d.reward is None else "%.3f" % d.reward)
        off = d.p_off or 0.0
        self.vals["off"].configure(text="-" if d.p_off is None else "%.3f" % off,
                                   fg=RED if off > 0.5 else AMBER if off > 0.1 else INK)
        self.vals["mode"].configure(text="sampled" if d.sampling else "mixture mean")
        self.bar.delete("all"); mid = 115
        self.bar.create_rectangle(mid, 0, mid - self.action * mid, 8, fill=BLUE, width=0)   # left = left
        self.bar.create_line(mid, 0, mid, 8, fill=INK)
        if self.paused: msg, col = "Paused", DIM
        elif off > 0.5: msg, col = "The model predicts the car has left the track. Press R to restart.", RED
        elif self.trust and d.step_count >= self.trust:
            msg, col = "Past step %d: half of the test dreams had drifted from reality by here" % self.trust, AMBER
        else: msg, col = "Dreaming", GREEN
        self.status.configure(text=msg, fg=col)


if __name__ == "__main__":
    root = tk.Tk()
    Viewer(root)
    root.mainloop()
