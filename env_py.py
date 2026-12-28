"""Pure-NumPy implementation of the racing environment.

A direct port of src/env.c, used automatically when the compiled library is not
available (for example on Windows without a C toolchain). Same RNG, same draw
order and same dynamics, so episodes match the C version.
"""
import numpy as np

IMG, ROWCAR, COLCAR = 64, 44, 32
R0, TW, SPD, TURN, PXS = 10.0, 1.60, 0.35, 0.090, 0.109375
KWAVE = 6
TWO_PI = 6.283185307179586
MASK64 = (1 << 64) - 1

GRASS = (60, 140, 60); EDGE = (235, 235, 235)
CENTRE = (220, 200, 60); ROAD = (105, 105, 110); CAR = (210, 40, 40)

_WAVY = [False]
def set_wavy(on=True): _WAVY[0] = bool(on)

# pixel grid, built once: forward/right offsets in world units
_FWD = (ROWCAR - np.arange(IMG, dtype=np.float64))[:, None] * PXS      # (64,1)
_RGT = (np.arange(IMG, dtype=np.float64) - COLCAR)[None, :] * PXS      # (1,64)


class RaceEnv:
    def __init__(self, max_T=250):
        self.max_T = max_T
        self.rng = 0

    # ---- rng: xorshift64*, identical to the C version -------------------
    def _rnd(self):
        x = self.rng
        x ^= x >> 12; x &= MASK64
        x ^= (x << 25) & MASK64
        x ^= x >> 27
        self.rng = x
        return (((x * 2685821657736338717) & MASK64) >> 11) / 9007199254740992.0

    def _gauss(self):
        u1, u2 = self._rnd(), self._rnd()
        if u1 < 1e-12: u1 = 1e-12
        return np.sqrt(-2.0 * np.log(u1)) * np.cos(TWO_PI * u2)

    # ---- track ----------------------------------------------------------
    def _r_c(self, th):
        return R0 * (1.0 + self.a1 * np.sin(th + self.p1)
                         + self.a2 * np.sin(2.0 * th + self.p2)
                         + self.a3 * np.sin(3.0 * th + self.p3)
                         + self.a4 * np.sin(KWAVE * th + self.p4))

    def _offset_of(self, x, y):
        return np.hypot(x, y) - self._r_c(np.arctan2(y, x))

    def _tangent_of(self, th, d):
        e = 1e-4
        r1, r2 = self._r_c(th - e), self._r_c(th + e)
        dx = (r2 * np.cos(th + e) - r1 * np.cos(th - e)) * d
        dy = (r2 * np.sin(th + e) - r1 * np.sin(th - e)) * d
        n = np.sqrt(dx * dx + dy * dy) + 1e-12
        return dx / n, dy / n

    # ---- api -------------------------------------------------------------
    def reset(self, seed=0):
        self.rng = (int(seed) * 6364136223846793005 + 1442695040888963407) & MASK64
        for _ in range(8): self._rnd()
        if _WAVY[0]:
            self.a1 = 0.025 * self._rnd(); self.a2 = 0.020 * self._rnd()
            self.a3 = 0.015 * self._rnd(); self.a4 = 0.050 + 0.030 * self._rnd()
            self.p1 = TWO_PI * self._rnd(); self.p2 = TWO_PI * self._rnd()
            self.p3 = TWO_PI * self._rnd(); self.p4 = TWO_PI * self._rnd()
        else:
            self.a1 = 0.070 * self._rnd(); self.a2 = 0.055 * self._rnd()
            self.a3 = 0.040 * self._rnd()
            self.p1 = TWO_PI * self._rnd(); self.p2 = TWO_PI * self._rnd()
            self.p3 = TWO_PI * self._rnd()
            self.a4 = 0.0; self.p4 = 0.0
        self._dir = 1 if self._rnd() < 0.5 else -1
        th0 = TWO_PI * self._rnd()
        off = (self._rnd() * 2.0 - 1.0) * 0.45 * TW
        r = self._r_c(th0) + off
        self.x, self.y = r * np.cos(th0), r * np.sin(th0)
        tx, ty = self._tangent_of(th0, self._dir)
        self.th = np.arctan2(ty, tx) + 0.10 * self._gauss()
        self.t, self.prev_a = 0, 0.0
        return self.render()

    def step(self, a):
        a = float(np.clip(a, -1.0, 1.0))
        self.th += a * TURN
        self.x += SPD * np.cos(self.th)
        self.y += SPD * np.sin(self.th)
        self.t += 1
        d = abs(self._offset_of(self.x, self.y)) / TW
        if d >= 1.0: r, done = 0.0, True
        else:        r, done = 1.0 - d * d - 0.01 * a * a, False
        if self.t >= self.max_T: done = True
        return self.render(), r, done

    def render(self):
        ct, st = np.cos(self.th), np.sin(self.th)
        wx = self.x + _FWD * ct + _RGT * st
        wy = self.y + _FWD * st - _RGT * ct
        o = np.abs(self._offset_of(wx, wy))
        img = np.empty((IMG, IMG, 3), np.uint8)
        img[:] = ROAD
        img[o < 0.09 * TW] = CENTRE
        img[o > 0.88 * TW] = EDGE
        img[o > TW] = GRASS
        img[ROWCAR-4:ROWCAR+4, COLCAR-2:COLCAR+3] = CAR
        return img

    @property
    def offset(self): return self._offset_of(self.x, self.y) / TW

    @property
    def direction(self): return self._dir

    # ---- exploratory data-collection policy -------------------------------
    def _explore_action(self, noise, bias):
        pn = np.hypot(self.x, self.y) + 1e-12
        o = self._offset_of(self.x, self.y) / TW
        dotL = (-self.x * np.sin(self.th) + self.y * np.cos(self.th)) / pn
        tx, ty = self._tangent_of(np.arctan2(self.y, self.x), self._dir)
        dh = np.arctan2(ty, tx) - self.th
        while dh > np.pi:  dh -= TWO_PI
        while dh < -np.pi: dh += TWO_PI
        want = bias * (6.0 * dh - 1.6 * o * dotL)
        self.prev_a = 0.80 * self.prev_a + noise * self._gauss()
        return float(np.clip(want + self.prev_a, -1.0, 1.0))


def collect(seed0, n_ep, max_T, noise=0.22, bias=0.55):
    F = np.zeros((n_ep, max_T, IMG, IMG, 3), np.uint8)
    A = np.zeros((n_ep, max_T), np.float32); R = np.zeros((n_ep, max_T), np.float32)
    D = np.zeros((n_ep, max_T), np.uint8);   O = np.zeros((n_ep, max_T), np.float32)
    L = np.zeros(n_ep, np.int32)
    e = RaceEnv(max_T=max_T)
    for ep in range(n_ep):
        e.reset(seed0 + ep)
        t = 0
        for t in range(max_T):
            F[ep, t] = e.render()
            O[ep, t] = e.offset
            a = e._explore_action(noise, bias)
            _, r, d = e.step(a)
            A[ep, t], R[ep, t], D[ep, t] = a, r, d
            if d:
                t += 1
                break
        else:
            t = max_T
        L[ep] = t
    return F, A, R, D, L, O
